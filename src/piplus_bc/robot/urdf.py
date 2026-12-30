import numpy as np
from scipy.spatial.transform import Rotation


def _pos(node):
    return np.fromstring(node.get("pos", "0 0 0"), sep=" ")


def _rot(node):
    if "axisangle" in node.attrib:
        a = np.fromstring(node.get("axisangle"), sep=" ")
        return Rotation.from_rotvec(a[:3] * a[3])
    q = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
    return Rotation.from_quat(np.roll(q, -1))
