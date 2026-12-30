"""Pi's state representation and body probes for upstream SuperVisualMimic.

The only difference in the floating-base storage convention is that the angular
velocity in our 57-vector is local (MuJoCo qvel). NPZ angular velocities are world.
"""

from __future__ import annotations

import numpy as np
import torch
from supervisualmimic.terrain.boxes import nearest_box, pad_boxes, signed_distance
from torch import nn

from piplus_bc.onboard.geometry import Geometry, _margin, _skeleton

from .course import EDITION


def sole_samples(sole):
    """On the V4 straight both x and y extrema occur at capsule endpoints."""
    if EDITION == "v4":
        return sole.unflatten(1, (4, 17))[:, :, ::16].flatten(1, 2)
    return sole


def foot_margins(samples):
    """Signed overlap per sole. A foot touching the line still counts in V4."""
    y = samples[..., 1]
    if EDITION != "v4":
        return _margin(samples[..., 0], y)
    # Line centres at y=1.00/1.50 m, projected sole capsule radius 10 mm.
    # Combine the two feet *after* testing both edges for each foot. Two
    # soles outside opposite edges must never form an artificial in-bounds span.
    margin = torch.minimum(y.amax(-1) - (1.00 - 0.01), (1.50 + 0.01) - y.amin(-1))
    return torch.where(margin.abs() <= 1e-7, 0.0, margin)


def rotate(R, v):
    return (R * v.unsqueeze(-2)).sum(-1)


def matrix(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).unflatten(-1, (3, 3))


def box_table(boxes):
    """Convert local scene rows to SVM full dimensions. Empty lanes supported."""
    rows = []
    for scene in boxes:
        data = [[x, y, h / 2, 1, 0, 0, 0, 2 * w, 2 * w, h] for x, y, w, h, *_ in scene]
        rows.append(
            pad_boxes(torch.tensor(data, dtype=torch.float32).reshape(-1, 10), 3)
        )
    return torch.stack(rows)


class Terrain(nn.Module):
    """199 conservatively covering sphere probes, including box-shaped links."""

    dim = 796
    reach = 0.25
    # Base, both feet, both upper arms, both wrists, head.
    keys = (0, 6, 12, 15, 19, 16, 20, 22)

    def __init__(self, device, table):
        super().__init__()
        self.fk = Geometry(device)
        self.sole = sole_samples(self.fk.sole)
        if EDITION == "v4":
            # Visual shoulder shells have no collision primitives. Approximate
            # them and the upper arm and forearm separately for the RGB-D rays.
            # Allow for the scalloping between spheres along the upper arm.
            # Entries are (FK frame, local y, local z, radius), in metres.
            spheres = []
            for first, side in ((13, -1), (17, 1)):
                spheres.extend(
                    (
                        (first, 0.016 * side, 0, 0.036),
                        (first + 1, 0, -0.005, 0.036),
                        (first + 2, 0, 0.031, 0.038),
                        (first + 2, 0, 0, 0.042),
                        (first + 2, 0, -0.028, 0.041),
                        (first + 3, 0, -0.050, 0.0298),
                        (first + 3, 0, -0.086, 0.023),
                        (first + 3, 0, -0.126, 0.0298),
                    )
                )
            self.arm_indices = torch.tensor([i for i, *_ in spheres], device=device)
            self.arm_offsets = torch.tensor(
                [[0, y, z] for _, y, z, _ in spheres],
                dtype=torch.float32,
                device=device,
            )
            self.arm_radii = torch.tensor(
                [[r] for *_, r in spheres], dtype=torch.float32, device=device
            )
        self.register_buffer("table", table.to(device), persistent=False)
        parent, _, skew, _ = _skeleton()
        axes = np.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], -1)
        ancestry = np.zeros((len(self.keys), 22))
        for i, body in enumerate(self.keys):
            while body:
                ancestry[i, body - 1] = 1.0
                body = parent[body]
        offsets = np.zeros((len(self.keys), 3))
        offsets[1:3] = [-0.0272, 0, -0.05]
        offsets[5:7, 2] = -0.126
        offsets[7, 2] = 0.06
        self.axes = torch.tensor(axes, dtype=torch.float32, device=device)
        self.ancestry = torch.tensor(ancestry, dtype=torch.float32, device=device)
        self.offsets = torch.tensor(offsets, dtype=torch.float32, device=device)
        self.indices = torch.tensor(self.keys, device=device)
        if len(self.fk.frame) * 4 != self.dim:
            raise RuntimeError("Unexpected Pi collision model")

    def frames(self, aux, q):
        return self.fk._frames(aux[:, :3], matrix(aux[:, 3:7]), q)

    def probes(self, frames):
        f = frames.index_select(1, self.fk.frame)
        return f[..., 3] + rotate(f[..., :3], self.fk.offset)

    def from_frames(self, frames, boxes, return_gap=False):
        pts = self.probes(frames)
        nearest = nearest_box(pts, boxes)
        dist, normal = signed_distance(pts, nearest)
        clearance = ((dist - self.fk.radius) / self.reach).clamp(-1.0, 1.0)
        normal_b = normal @ frames[:, 0, :, :3]
        feats = torch.cat(
            [
                clearance,
                (normal_b * (1.0 - clearance).clamp(0.0, 1.0)[..., None]).flatten(1),
            ],
            -1,
        )
        if not return_gap:
            return feats
        # Ground participates in the physical model, never in the obstacle loss.
        delta = (pts - nearest[..., :3]).abs() - 0.5 * nearest[..., 7:10]
        gap = delta.relu().norm(dim=-1) + delta.amax(-1).clamp_max(0) - self.fk.radius
        return feats, gap.amin(-1)

    def forward(self, aux, q, ids):
        return self.from_frames(self.frames(aux, q), self.table[ids])

    def bodies(self, frames, state):
        key = frames.index_select(1, self.indices)
        rot = key[..., :3]
        pos = key[..., 3] + rotate(rot, self.offsets)
        root_omega = rotate(frames[:, 0, :, :3], state[:, 32:35])
        axis = rotate(frames[:, 1:, :, :3], self.axes)
        angular = axis * state[:, 35:, None]
        summed = self.ancestry @ angular
        omega = summed + root_omega[:, None]
        vel = state[:, None, 29:32] + torch.linalg.cross(
            omega, pos - state[:, None, :3]
        )
        vel -= self.ancestry @ torch.linalg.cross(
            angular, frames[:, 1:, :, 3] - state[:, None, :3]
        )
        return pos, rot, vel, omega

    def feet(self, frames):
        ankle = frames[:, 6:13:6]
        samples = self.sole @ ankle[..., :3].transpose(-1, -2) + ankle[:, :, None, :, 3]
        margin = foot_margins(samples)
        heel = samples[..., 0].amax(dim=(-1, -2)) + 0.01
        return margin, heel

    def occluders(self, frames):
        if EDITION == "v4":
            f = frames.index_select(1, self.arm_indices)
            centers = f[..., 3] + rotate(f[..., :3], self.arm_offsets)
            return torch.cat((centers, self.arm_radii.expand(len(frames), -1, -1)), -1)
        elbow = frames[:, 16:21:4]
        arms = (
            elbow[:, :, None, :, 3] - self.fk.arm_d * elbow[:, :, None, :, 2]
        ).flatten(1, 2)
        return torch.cat((arms, torch.full_like(arms[..., :1], 0.0298)), -1)
