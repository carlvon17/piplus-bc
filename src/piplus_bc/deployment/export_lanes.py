"""Build the shallow RGB-D measurement graph. No learned parameters."""

import torch
from torch import nn

from piplus_bc.deployment.export_bc import export
from piplus_bc.robot.vision import Vision, _level


class LanePixels(nn.Module):
    def __init__(self):
        super().__init__()
        self.sensor = Vision("cpu", 144, 108)

    def forward(self, frame):
        g, neck, rgb, d = frame.split([3, 2, 46656, 15552], 1)
        origin, axes = self.sensor.head_pose(neck)
        level = _level(g)
        points = (
            origin[:, None]
            + (self.sensor.rays * (3 * d[:, :, None])) @ axes.transpose(1, 2)
        ) @ level.transpose(1, 2)
        x, y, z = points.unbind(2)
        r, green, b = rgb.reshape(1, -1, 3).unbind(2)
        bright = torch.maximum(torch.maximum(r, green), b)
        dim = torch.minimum(torch.minimum(r, green), b)
        floor = (z > -0.47) & (z < -0.285)
        white = floor & (dim > 0.26) & (dim > 0.64 * bright)
        bins = (y * 40 + 40).floor().clamp(0, 79).long()
        votes = []
        for distance in [0.32, 0.42, 0.53, 0.67, 0.84, 1.02]:
            painted = white & ((x - distance).abs() < 0.065) & (y.abs() < 1.0)
            votes.append(torch.zeros((1, 80)).scatter_add(1, bins, painted.float()))
        # Identify raised geometry using depth alone. RGB is for paint only.
        # Mask the near-field robot, the floor and clipped/invalid depth.
        valid = (d > 0.015) & (d < 0.999)
        box = (
            valid
            & (x > 0.24)
            & (x < 1.45)
            & (y.abs() < 0.63)
            & (z > -0.21)
            & (z < 0.12)
        )
        near = box & (y.abs() < 0.45)

        def count(a):
            return a.float().sum(1, keepdim=True)

        def nearest(a):
            return x.masked_fill(~a, 2.0).amin(1, keepdim=True)

        return torch.cat(
            votes + [count(box), count(near), nearest(near), count(valid & floor)], 1
        )


def export_lanes(output):
    export(
        LanePixels(),
        {"frame": torch.zeros(1, 62213)},
        ["lanes"],
        output,
    )
