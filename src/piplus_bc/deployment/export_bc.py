"""Export the frozen Pi Plus supervised checkpoint as a BotLab signal graph.

Use ./reproduce.sh export with the BotLab SDK on PYTHONPATH.
The resulting project only needs the standard BotLab runtime.
"""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import onnx
import torch
import yaml
from torch import nn

from piplus_bc.checkpoint import actor_from
from piplus_bc.course import EDITION, fixtures
from piplus_bc.learning import VisualController
from piplus_bc.onboard.model import motor_spec
from piplus_bc.onboard.observer import Observer
from piplus_bc.onboard.sensors import Camera
from piplus_bc.physics import initial_state
from piplus_bc.robot.calibration import FOV
from piplus_bc.robot.model import SCENE, robot_xml
from piplus_bc.robot.proprio import Estimator
from piplus_bc.sensors import proprio

from ..paths import BC_PROJECT, CHECKPOINT, OUTPUTS, ROOT

PROJECT = Path(os.environ.get("PI_BOTLAB_RESULTS", OUTPUTS / "bc")) / BC_PROJECT.name
SOURCE = "1ee075fcd04c796ccf6a1d7b4dfa7f1817c2c3fe5c318f8e583412eceed1945b"
W, H = 144, 108
PIXELS = W * H
DEPTH_SCALE = 3.0
STATE = (22, 720, 10, 18, 1, 1, 3, 2, 1, 1)


class TraceEstimator(torch.overrides.TorchFunctionMode):
    """Lower two scalar mutations unsupported by the TorchScript ONNX tracer."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.fill_ and isinstance(args[1], bool):
            return args[0].fill_(int(args[1]))
        if func is torch.Tensor.lerp_:
            start, end, weight = args
            return start.add_((end - start) * weight)
        return func(*args, **(kwargs or {}))


class ProjectRGBD(nn.Module):
    """25 Hz. Project the registered BotLab RGB and normalized optical depth."""

    def __init__(self):
        super().__init__()
        self.cam = Camera("cpu", W, H)

    def forward(self, frame):
        gravity, neck, rgb, depth = frame.split([3, 2, 3 * PIXELS, PIXELS], 1)
        gray = rgb.reshape(1, H, W, 3) @ self.cam.luma
        grid, lines = self.cam.project(
            gray, depth.reshape(1, H, W) * DEPTH_SCALE, gravity, neck
        )
        return torch.cat((grid.flatten(1), lines.flatten(1)), 1)


class PolicyStep(nn.Module):
    """50 Hz. BotLab zero-initializes the second input and feeds output 2 back."""

    def __init__(self, actor):
        super().__init__()
        self.policy = VisualController(actor)

    def forward(self, obs, state):
        gravity, gyro, q, dq, command, grid, measured = obs.split(
            [3, 3, 22, 22, 3, 2400, 8], 1
        )
        prev, history, lines, foot, yaw, rate, velocity, xy, ready, odd = state.split(
            STATE, 1
        )
        fresh = ready < 0.5
        rest = self.policy.motors.rest
        row = proprio(gravity, gyro, q, dq, prev, rest)
        history = torch.where(
            fresh, row.repeat(1, 10), torch.cat((history[:, 72:], row), 1)
        )

        # Use the same FK, support-foot estimator and stripe filter as Sensors.read.
        # Give the in-place estimator its own storage, independent of ORT's input.
        est = Estimator(1, "cpu")
        est.goal = command
        est.last = foot.reshape(1, 2, 3, 3).clone()
        est.ready = ready[:, 0] > 0.5
        est.yaw, est.rate = yaw[:, 0].clone(), rate[:, 0].clone()
        est.velocity, est.xy = velocity.clone(), xy.clone()
        with TraceEstimator():
            body_v, goal = est.update(gravity, gyro, q)
        init_lines = obs.new_tensor([[0.0, 0.0, 0.0, 0.0, 1.0] * 2])
        observer = SimpleNamespace(
            lines=torch.where(fresh, init_lines, lines).reshape(1, 2, 5)
        )
        new_lines = measured.reshape(1, 2, 4) * (1 - odd[:, :, None])
        Observer.update_lines(observer, new_lines, body_v, gyro)
        target = self.policy(
            history.reshape(1, 10, 72),
            grid.reshape(1, 2, 40, 30),
            observer.lines,
            goal[:, :5],
        )
        memory = torch.cat(
            (
                target - rest,
                history,
                observer.lines.flatten(1),
                est.last.flatten(1),
                est.yaw[:, None],
                est.rate[:, None],
                est.velocity,
                est.xy,
                torch.ones_like(ready),
                1 - odd,
            ),
            1,
        )
        return target, memory


def export(net, inputs, outputs, path):
    torch.onnx.export(
        net.eval(),
        tuple(inputs.values()),
        path,
        dynamo=False,
        opset_version=18,
        input_names=list(inputs),
        output_names=outputs,
    )
    onnx.checker.check_model(str(path), full_check=True)


def dump(path, data):
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
    )


def stage(project):
    cfg = project / "config"
    robot = project / "assets/robot"
    cfg.mkdir(exist_ok=True, parents=True)
    robot.mkdir(exist_ok=True, parents=True)
    # Use the checked-in controller and UI files as the only source for the export.
    for item in (
        "main.py",
        "controller.py",
        "botlab.identity.json",
        "README.md",
        "config/metrics.yaml",
        "config/watch.yaml",
    ):
        shutil.copyfile(BC_PROJECT / item, project / item)
    legal = project / "licenses"
    legal.mkdir(exist_ok=True)
    for file, name in [
        ("data/robot/LICENSE", "Pi-Plus-Pro"),
        ("third_party/LICENSE.Tiangong-LoNG", "Tiangong-LoNG"),
        ("third_party/supervisualmimic/LICENSE", "SuperVisualMimic"),
        ("third_party/supervisualmimic/NOTICE", "SuperVisualMimic-NOTICE"),
    ]:
        shutil.copyfile(ROOT / file, legal / f"{name}.txt")
    (scene,) = fixtures("original")
    tree = ET.fromstring(robot_xml())
    del tree.find("compiler").attrib["assetdir"]
    for obj in tree.findall(".//*[@file]"):
        src = SCENE.parent / obj.attrib["file"]
        dest = robot / obj.attrib["file"]
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dest)
    cam = tree.find(".//camera[@name='nav_camera']")
    for key in ("sensorsize", "focalpixel", "principalpixel"):
        cam.attrib.pop(key, None)
    cam.set("fovy", str(FOV))
    cam.set("resolution", f"{W} {H}")
    # Show the slalom from the side, with the start on the left. Keep the
    # original camera clipping distances in metres when changing the extent.
    extent = 2.4
    tree.find("statistic").attrib.update(center="1.48 1.25 0.17", extent=str(extent))
    tree.find("visual/global").attrib.update(azimuth="270", elevation="-46")
    tree.find("visual/map").attrib.update(
        znear=str(0.004 / extent), zfar=str(40 / extent)
    )
    ET.indent(tree)
    (robot / "scene.xml").write_text(ET.tostring(tree, encoding="unicode"))
    spec = motor_spec()
    dump(
        cfg / "robot.preset.yaml",
        {
            "kind": "robot",
            "label": "Pi Plus Pro · 22 DOF",
            "autoActuators": False,
            "actionDimension": 22,
            "jointQposOffset": 7,
            "jointQvelOffset": 6,
            "jointNames": spec["names"],
            "limits": {
                "position": dict(
                    zip(spec["names"], spec["joint_limits_rad"], strict=True)
                ),
                "effort": {
                    name: [-limit, limit]
                    for name, limit in zip(
                        spec["names"], spec["effort_max_nm"], strict=True
                    )
                },
            },
            "limitPdTargetToJointRange": True,
            "defaultJointPositions": spec["standing_rad"],
            "actionScale": 1.0,
            "kp": spec["kp"],
            "kd": spec["kd"],
            "initialQpos": initial_state(scene.start_xyyaw)[:29].tolist(),
            "initialQvel": [0.0] * 28,
        },
    )
    dump(
        cfg / "camera.preset.yaml",
        {
            "kind": "sensor",
            "label": "头部 RGB-D",
            "outputMode": "rgbd",
            "targetKind": "body",
            "target": "camera_link",
            "rayAlignment": "body",
            "cameraOffsetFrame": "body",
            "cameraOffset": list(map(float, cam.get("pos").split())),
            "cameraRotationMode": "xyaxes",
            "cameraXyaxes": list(map(float, cam.get("xyaxes").split())),
            "width": W,
            "height": H,
            "fov": FOV,
            "near": 0.004,
            "far": 40,
            "depthScale": DEPTH_SCALE,
            "depthBackend": "render",
            "readbackMode": "sync",
            "depthReadbackFormat": "linear-float32",
            "strictReadbackIntervalMs": 0,
            "realtimeReadbackIntervalMs": 0,
            "raycastGeomGroups": [0, 1, 2, 4, 5],
        },
    )
    runtime = yaml.safe_load(
        (BC_PROJECT / "config/runtime.yaml").read_text(encoding="utf-8")
    )
    dump(
        cfg / "runtime.yaml",
        {
            "name": runtime["name"],
            "control_hz": 50,
            "physics_hz": 1000,
            "camera_decimation": 2,
            "relative_goal": scene.command.round(9).tolist(),
            "display_goal_xy": scene.goal_xyyaw[:2],
            "steps": scene.budget_steps,
        },
    )


def main():
    if EDITION != "v4" or hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Expected the V4 261228 supervised refine checkpoint")
    torch.set_num_threads(1)
    # The boolean floor and stripe masks in _lines use in-place &=.
    torch.onnx.register_custom_op_symbolic(
        "aten::__iand_", lambda g, a, b: g.op("And", a, b), 18
    )

    # Static rank-two height map. Avoid the legacy exporter's scalar-only If
    # branch, whose Squeeze path obscures the 1 x 1201 grid in shape inference.
    @torch.onnx.symbolic_helper.parse_args("v", "i", "v", "v", "s", "b")
    def scatter(g, grid, dim, cells, heights, reduction, include):
        assert reduction == "amax" and dim == 1 and include
        return g.op(
            "ScatterElements", grid, cells, heights, axis_i=1, reduction_s="max"
        )

    torch.onnx.register_custom_op_symbolic("aten::scatter_reduce", scatter, 18)
    actor, cfg, step = actor_from(CHECKPOINT)
    assert (cfg.seed, step) == (261228, 3000)
    if PROJECT.exists() or PROJECT.with_suffix(".botlab.zip").exists():
        raise FileExistsError(
            f"Choose an unused PI_BOTLAB_RESULTS directory: {PROJECT.parent}"
        )
    stage(PROJECT)
    models = PROJECT / "assets/models"
    models.mkdir(exist_ok=True)
    export(
        ProjectRGBD(),
        {"frame": torch.zeros(1, 5 + 4 * PIXELS)},
        ["features"],
        models / "rgbd.onnx",
    )
    export(
        PolicyStep(actor),
        {"obs": torch.zeros(1, 2461), "state": torch.zeros(1, sum(STATE))},
        ["target_rad", "next_state"],
        models / "supervised.onnx",
    )
    archive = PROJECT.with_suffix(".botlab.zip")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "botlab._cli",
            "build",
            str(PROJECT),
            "--out",
            str(archive),
        ],
        check=True,
    )
    with ZipFile(archive) as bundle:
        (PROJECT / "botlab.project.json").write_bytes(
            bundle.read("botlab.project.json")
        )


if __name__ == "__main__":
    main()
