"""Pi Plus Pro model, MJCF limits and motor parameters."""

import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
import yaml

from ..paths import ROBOT as ASSETS
from . import calibration as cal

SCENE = ASSETS / "scene.xml"
INITIAL = np.array(
    yaml.safe_load((ASSETS / "pro.preset.yaml").read_text())["initialQpos"]
)
Q0 = INITIAL[7:].copy()
# The asset supplies PD gains for 20 motors. The two newly actuated head joints
# use simulation gains, with their original joint effort limits.
KP = np.array([*cal.KP, 8.0, 8.0])
KD = np.array([*cal.KD, 0.32, 0.24])

JOINT_MIRROR = (*range(6, 12), *range(6), *range(16, 20), *range(12, 16), 20, 21)
JOINT_SIGN = (1, -1, -1, 1, 1, -1) * 2 + (1, -1, -1, 1) * 2 + (-1, 1)
ACTION_MIRROR = (0, 1, 2, 7, 8, 9, 10, 3, 4, 5, 6, 11, 12)
ACTION_SIGN = (1, -1, -1) + (1, -1, -1, 1) * 2 + (-1, 1)


def _joint_bounds(root):
    """Pi's original motors are direct, unit-gear torque controls."""
    joints = root.findall("./worldbody//joint[@range]")
    names = tuple(j.attrib["name"] for j in joints)
    if len(set(names)) != 22 or len(names) != len(Q0):
        raise ValueError("Expected 22 Pi Plus joints in preset order")
    positions = np.array([j.attrib["range"].split() for j in joints], dtype=float)
    forces = np.array(
        [j.attrib["actuatorfrcrange"].split() for j in joints], dtype=float
    )
    for limits in (positions, forces):
        if (
            limits.shape != (22, 2)
            or not np.isfinite(limits).all()
            or (limits[:, 0] >= limits[:, 1]).any()
        ):
            raise ValueError("Invalid MJCF joint bounds")
    if not np.array_equal(forces[:, 0], -forces[:, 1]):
        raise ValueError(
            "The Pi Plus effort controller requires symmetric torque limits"
        )
    motors = root.findall("./actuator/motor")
    if tuple(m.attrib["joint"] for m in motors) != names[:-2]:
        raise ValueError("Unexpected Pi Plus factory motor order")
    for motor, bounds in zip(motors, forces[:-2], strict=True):
        if not np.array_equal(
            np.array(motor.attrib["ctrlrange"].split(), dtype=float), bounds
        ):
            raise ValueError(
                f"Motor and joint limits disagree for {motor.attrib['joint']}"
            )
    return names, positions, forces[:, 1].copy()


JOINT_NAMES, LIMITS, EFFORT = _joint_bounds(ET.parse(SCENE).getroot())


def robot_xml():
    """Create a private MJCF string with the original scene and active neck."""
    root = ET.parse(SCENE).getroot()
    root.find("compiler").set("assetdir", str(SCENE.parent))
    equality = root.find("equality")
    for joint in JOINT_NAMES[-2:]:
        lock = equality.find(f"joint[@joint1='{joint}']")
        if lock is None:
            raise ValueError(f"Missing factory neck constraint for {joint}")
        equality.remove(lock)
        ET.SubElement(
            root.find("actuator"),
            "motor",
            name=joint,
            joint=joint,
            ctrlrange=root.find(f"./worldbody//joint[@name='{joint}']").attrib[
                "actuatorfrcrange"
            ],
        )
    if len(equality) == 0:
        root.remove(equality)
    return ET.tostring(root, encoding="unicode")


def make_model():
    """Compile one simulation model. Keep each environment's mutable boxes private."""
    import mujoco as mj

    m = mj.MjModel.from_xml_string(robot_xml())
    if (m.nq, m.nv, m.nu) != (29, 28, 22) or not np.array_equal(
        m.actuator_trnid[:, 0], np.arange(1, 23)
    ):
        raise ValueError("Unexpected Pi Plus Pro joint/actuator order")
    return m


@lru_cache(maxsize=3)
def _panel_tint(index):
    """Relative panel colours from the original box material."""
    body = ET.parse(SCENE).find(f".//body[@name='hb_obstacle_{index:02d}']")
    colors = np.array(
        [np.fromstring(g.attrib["rgba"], sep=" ")[:3] for g in body.findall("geom")[1:]]
    )
    return colors / colors[0]


def set_boxes(m, boxes):
    """Reset three static square boxes before mj_forward. Rows: x y halfwidth height RGB.

    The original obstacle bodies have a single axis-aligned collision leaf in
    each local BVH. Update the bounds as well as the collision shape and all
    visible panels, without recompiling the robot on each reset.
    """
    boxes = np.asarray(boxes, dtype=float)
    if (
        boxes.shape != (3, 7)
        or not np.isfinite(boxes).all()
        or np.any(boxes[:, 2:4] <= 0)
        or np.any((boxes[:, 4:] < 0) | (boxes[:, 4:] > 1))
    ):
        raise ValueError(
            "Expected (3,7) finite boxes with positive dimensions and RGB in [0,1]"
        )
    for i, (x, y, w, h, r, g, b) in enumerate(boxes, 1):
        body = m.body(f"hb_obstacle_{i:02d}").id
        first = m.geom(f"hb_obstacle_geom_{i:02d}").id
        node = m.body_bvhadr[body]
        if (
            m.body_bvhnum[body] != 1
            or m.bvh_nodeid[node] != first
            or m.body_geomadr[body] != first
        ):
            raise ValueError("Unexpected obstacle collision geometry")
        m.body_pos[body] = (x, y, h * 0.5)
        half = np.array([w, w, h * 0.5])
        m.bvh_aabb[node, 3:] = half
        ids = slice(first, first + m.body_geomnum[body])
        scale = half / m.geom_size[first]
        m.geom_size[ids] *= scale
        m.geom_pos[ids] *= scale
        m.geom_aabb[ids, 3:] = m.geom_size[ids]
        m.geom_rbound[ids] = np.linalg.norm(m.geom_size[ids], axis=1)
        m.geom_rgba[first + 1 : ids.stop, :3] = np.clip(
            _panel_tint(i) * (r, g, b), 0.0, 1.0
        )
