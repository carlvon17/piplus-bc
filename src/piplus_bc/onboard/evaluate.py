"""Independent deterministic Pi Plus MuJoCo checks. No training, AMP or teacher."""

import xml.etree.ElementTree as ET

import mujoco as mj
import torch

from piplus_bc.robot.calibration import FOV
from piplus_bc.robot.model import robot_xml

from .sensors import Camera


class Native(Camera):
    """MuJoCo's own camera, including limbs, panels and the floor texture."""

    def __init__(self, sim):
        super().__init__("cpu", 144, 108)
        src = ET.fromstring(robot_xml())
        camera = src.find('.//camera[@name="nav_camera"]')
        for key in ("sensorsize", "focalpixel", "principalpixel"):
            camera.attrib.pop(key, None)
        camera.set("fovy", str(FOV))
        m = mj.MjModel.from_xml_string(ET.tostring(src, encoding="unicode"))
        sim.models[0] = m
        self.data = sim.data[0] = mj.MjData(m)
        m.vis.quality.offsamples = 0
        self.renderer = mj.Renderer(m, height=self.height, width=self.width)
        self.opts = mj.MjvOption()
        self.opts.geomgroup[3] = 0

    def observe(self, pos, rot, q, boxes, occluders=None, noise=False):
        r = self.renderer
        r.update_scene(self.data, camera="nav_camera", scene_option=self.opts)
        r.disable_depth_rendering()
        intensity = (torch.from_numpy(r.render()).float() @ self.luma) / 255
        r.enable_depth_rendering()
        depth = torch.from_numpy(r.render())
        return self.project(intensity[None], depth[None], -rot[:, 2], q[:, 20:])
