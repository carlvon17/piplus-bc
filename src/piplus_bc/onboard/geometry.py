"""Training-only differentiable geometry for the Pi Plus Pro three-box straight.

The physical simulator and competition referee remain authoritative. Sphere
envelopes cover the actual collision primitives, not the appearance meshes.
All distances are metres. Right leg/arm precede left as in the MJCF.
"""

import math
import xml.etree.ElementTree as ET

import numpy as np
import torch

from piplus_bc.robot.course import sole_points
from piplus_bc.robot.model import JOINT_NAMES, SCENE
from piplus_bc.robot.urdf import _pos, _rot


def _cover(geom):
    """Conservative sphere cover. Bound capsule cylinder and caps separately."""
    kind = geom.get("type", "sphere")
    size = np.fromstring(geom.get("size"), sep=" ")
    if kind == "box":
        n = np.ceil(2 * size / 0.055).astype(int)
        xyz = np.indices(n).reshape(3, -1).T
        points = ((2 * xyz + 1) / n - 1) * size
        radius = np.linalg.norm(size / n)
    elif kind == "capsule":
        r, h = size
        n = math.ceil(2 * h / 0.025)
        points = np.zeros((n + 1, 3))
        points[:, 2] = np.linspace(-h, h, n + 1)
        radius = math.hypot(r, h / n)
    elif kind == "sphere":
        points, radius = np.zeros((1, 3)), size[0]
    else:
        raise ValueError(f"Unexpected colliding shape {kind}")
    return _pos(geom) + points @ _rot(geom).as_matrix().T, radius


def _skeleton():
    """Precompute Rodrigues coefficients and fixed link offsets once."""
    root = ET.parse(SCENE).find("./worldbody/body[@name='base_link']")
    n = len(JOINT_NAMES) + 1
    parent = np.zeros(n, dtype=np.int64)
    rest = np.tile(np.eye(4), (n, 1, 1))
    skew = np.zeros((n - 1, 4, 4))
    proxies = []

    def visit(body, frame, offset):
        joint = body.find("joint")
        if body is not root:
            offset = offset + _pos(body)
            if joint is not None:
                i = JOINT_NAMES.index(joint.get("name"))
                x, y, z = np.fromstring(joint.get("axis"), sep=" ")
                skew[i, :3, :3] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
                parent[i + 1] = frame
                rest[i + 1, :3, 3] = offset
                frame, offset = i + 1, np.zeros(3)
                # Pi's neck rest axisangle cancels its joint reference.
                reference = float(joint.get("ref", "0")) * np.array([x, y, z])
                if not np.allclose(_pos(joint), 0) or not np.allclose(
                    _rot(body).as_rotvec(), reference
                ):
                    raise ValueError("Expected axis-aligned zero-offset hinge")
            elif not np.allclose(_rot(body).as_rotvec(), 0):
                raise ValueError("Unexpected fixed link rotation")
        for geom in body.findall("geom"):
            if geom.get("contype") == geom.get("conaffinity") == "0":
                continue
            xyz, radius = _cover(geom)
            proxies.extend((frame, p, radius) for p in xyz + offset)
        for child in body.findall("body"):
            visit(child, frame, offset)

    visit(root, 0, np.zeros(3))
    return parent, rest, skew, proxies


def _margin(x, y):
    """Differentiable course.sole_margin including joins at the drill endpoints."""
    y = y.abs()

    def norm(u, v):
        # Unlike sqrt(u*u+v*v), the gradient is finite at the origin.
        return torch.linalg.vector_norm(torch.stack((u, v), -1), dim=-1)

    left = norm(x, y)
    right = norm(x - 5, y)

    def boundary(r):
        span = math.sqrt(2 * r + 1)
        corner = norm((x - (5 - span)).relu(), y - r)
        arc = torch.minimum(corner, (right - (r + 1)).abs())
        dist = torch.where(r * (x - 5) + span * y >= 0, arc, corner)
        inside = ((x <= 5) & (y <= r)) | (right <= r + 1)
        return torch.where(x < 0, r - left, torch.where(inside, dist, -dist))

    d = torch.minimum(boundary(1.5), -boundary(1.0))
    interior = (
        (x < -0.16) | ((x > 0.20) & (x < 2.75)) | (x > 5.2) | ((x > 3.7) & (y > 1.7))
    )
    return (d - 0.020 - torch.where(interior, 0.00002, 0.00482)).amin(-1)


class Geometry:
    terrain_dim = 32

    def __init__(self, device):
        def tensor(value, dtype=torch.float32):
            return torch.as_tensor(np.asarray(value), device=device, dtype=dtype)

        parent, rest, skew, proxies = _skeleton()
        self.rest = tensor(rest)
        self.skew = tensor(skew)
        self.skew2 = tensor(skew @ skew)
        # Binary lifting composes all 22 chains in just three batched products.
        self.parents = []
        while parent.any():
            self.parents.append(tensor(parent, torch.long))
            parent = parent[parent]
        frame, xyz, radius = zip(*proxies, strict=True)
        self.frame = tensor(frame, torch.long)
        self.offset = tensor(xyz)
        self.radius = tensor(radius)
        # Per-link minima for pelvis/torso, each hip through ankle, upper arm,
        # forearm including wrist, and head. Only for the model and critic.
        group = [
            0,
            1,
            2,
            3,
            4,
            5,
            5,
            6,
            7,
            8,
            9,
            10,
            10,
            11,
            11,
            11,
            12,
            13,
            13,
            13,
            14,
            15,
            15,
        ]
        self.group = tensor([group[f] for f in frame], torch.long)
        self.sole = sole_points(torch.device(device), torch.float32)
        self.arm_d = tensor([0.05, 0.126])[:, None]

    def _frames(self, pos, rot, q):
        a = q[:, :, None, None]
        local = self.rest[1:] + a.sin() * self.skew + (1 - a.cos()) * self.skew2
        frames = torch.cat((self.rest[:1].expand(len(q), 1, 4, 4), local), 1)
        for parent in self.parents:
            frames = frames.index_select(1, parent) @ frames
        root = torch.cat((rot, pos[..., None]), 2)
        return root[:, None] @ frames

    def __call__(self, pos, rot, q, boxes):
        frames = self._frames(pos, rot, q)
        feet = frames[:, 6:13:6]
        foot_pos, foot_rot = feet[..., 3], feet[..., :3]
        sole = self.sole @ foot_rot.transpose(-1, -2) + foot_pos[:, :, None]
        # Match the referee's 10 mm sole radius, 10 mm stripe allowance and
        # larger numerical safety allowance near the joins of this straight.
        sx, sy, sz = sole.unbind(-1)
        margin = _margin(sx, sy)
        floor = (sz.reshape(-1, 2, 4, 17)[..., ::16] - 0.010).flatten(1)

        elbows = frames[:, 16:21:4]
        wrists = elbows[..., 3][:, :, None] - self.arm_d * elbows[..., 2][:, :, None]
        arms = wrists.flatten(1, 2)
        occluders = torch.cat((arms, torch.full_like(arms[..., :1], 0.0298)), -1)

        transforms = frames.index_select(1, self.frame)
        centres = transforms[..., 3] + (transforms[..., :3] * self.offset[:, None]).sum(
            -1
        )
        bx, by, w, height = boxes[..., :4].unbind(-1)
        half = torch.stack((w, w, 0.5 * height), -1)
        centre = torch.stack((bx, by, 0.5 * height), -1)
        d = (centres[:, :, None] - centre[:, None]).abs() - half[:, None]
        # vector_norm has a finite subgradient when the centre is inside a box.
        sdf = torch.linalg.vector_norm(d.relu(), dim=-1) + d.amax(-1).clamp_max(0.0)
        gap_per_probe = sdf.amin(-1) - self.radius
        groups = q.new_full((len(q), 16), torch.inf).scatter_reduce(
            1, self.group.expand(len(q), -1), gap_per_probe, reduce="amin"
        )
        gap = gap_per_probe.amin(-1)
        terrain = torch.cat((groups * 4, floor * 12.5), 1).clamp(-1, 1)

        # P2. Repel only close approaches. Include other threatened body parts
        # so that resolving a hand conflict does not mask a simultaneous foot hit.
        threat = ((0.025 - groups) / 0.035).clamp(0, 2)
        p2 = 0.75 * threat.amax(1) + 0.25 * threat.sum(1).clamp_max(2)
        # P3. A foot well inside suffices, irrespective of the other foot.
        p3 = ((0.005 - margin.amax(1)) / 0.025).clamp(0, 2)
        # P4. Reward either retracting a threatened arm or raising it over the
        # rim. The larger longitudinal band makes the cue precede contact.
        separation = (arms[:, :, None] - centre[:, None]).abs() - half[:, None]
        reach = ((0.18 - separation[..., 0]) / 0.18).clamp(0, 1)
        lateral = ((0.085 - separation[..., 1]) / 0.085).clamp(0, 1)
        below = ((height[:, None] + 0.045 - arms[:, :, None, 2]) / 0.18).clamp(0, 1.5)
        p4 = (reach * lateral * below).amax((1, 2))
        # P5. Reduce projected stance width near boxes. A body turn or a
        # narrower step can both satisfy it. No sign, route or yaw is specified.
        near = ((0.22 - ((pos[:, :1] - bx).abs() - w)) / 0.22).clamp(0, 1).amax(1)
        width = sy.amax((1, 2)) - sy.amin((1, 2)) + 0.020
        p5 = near * ((width - 0.20) / 0.12).clamp(0, 1.5)
        return {
            "foot_pos": foot_pos,
            "foot_rot": foot_rot,
            "occluders": occluders,
            "margin": margin,
            "gap": gap,
            "terrain": terrain,
            "p2": p2,
            "p3": p3,
            "p4": p4,
            "p5": p5,
        }
