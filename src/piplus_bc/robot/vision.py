"""Pi Plus Pro onboard RGB-D projection and analytic simulation camera.

The camera uses the supplied BotLab 55-degree vertical FOV, by default sampled
at half resolution on each axis. Depth is optical-axis distance in metres.
The local grid follows LoNG IV-C: forward x, left y, 5 cm cells. Extra RGB
channels are pooled at the visible surface, with no segmentation or map.
Only the simulator uses scene geometry. Live inference calls project().
"""

import math

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from ..paths import ROBOT as ASSETS
from .calibration import FOV, OPTICAL_TO_BODY

NECK_REF = 0.6383716464042664


def _rot(yaw, pitch, roll=None):
    """Rz(yaw) Ry(pitch) [Rx(roll)], one rotation per environment."""
    c, s = yaw.cos(), yaw.sin()
    u, v = pitch.cos(), pitch.sin()
    z = torch.zeros_like(c)
    mat = torch.stack((c * u, -s, c * v, s * u, c, s * v, -v, z, u), -1).view(-1, 3, 3)
    if roll is None:
        return mat
    x, y = roll.cos(), roll.sin()
    return mat @ torch.stack((torch.ones_like(z), z, z, z, x, -y, z, y, x), -1).view(
        -1, 3, 3
    )


def _level(gravity):
    """Body to heading-relative level frame. No yaw estimate is needed."""
    up = F.normalize(-gravity, dim=1)
    _, y, z = up.unbind(-1)
    left = F.normalize(torch.stack((torch.zeros_like(y), z, -y), 1), dim=1)
    return torch.stack((torch.linalg.cross(left, up), left, up), 1)


class Vision:
    def __init__(self, device, width=72, height=54):
        self.device = torch.device(device)
        self.width, self.height = width, height
        self.focal = 0.5 * height / math.tan(math.radians(FOV) / 2)
        v, u = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        self.uv = torch.stack((u - (width - 1) * 0.5, v - (height - 1) * 0.5), -1).view(
            1, -1, 2
        )
        self.rays = F.pad(self.uv / self.focal, (0, 1), value=1)
        self.pivot = torch.tensor([0.0, -0.00025, 0.2256], device=device)
        self.arm = torch.tensor([0.047642 + 0.02256, 0.031484, 0.071792], device=device)
        ref = torch.tensor([NECK_REF], device=device)
        self.optical = _rot(ref * 0, -ref)[0] @ torch.tensor(
            OPTICAL_TO_BODY, device=device
        )
        self.size = 0
        self._texture = None

    def head_pose(self, neck):
        """Camera optical frame (right, down, forward) in floating-base coordinates."""
        r = _rot(neck[:, 0], neck[:, 1])
        return self.pivot + r @ self.arm, r @ self.optical

    def _grid(self, rgb, depth, rays, origin, rotation):
        n = depth.shape[0]
        d = depth.reshape(n, -1)
        p = (rays * d[..., None]) @ rotation.transpose(1, 2) + origin[:, None]
        x, y, z = p.unbind(-1)
        i = (x * 20 + 8).floor().long()
        j = (y * 20 + 15).floor().long()
        valid = (d >= 0.3) & (d < 3.0) & (i >= 0) & (i < 40) & (j >= 0) & (j < 30)
        cell = (30 * i + j).masked_fill(~valid, 1200)
        top = d.new_full((n, 1201), -torch.inf)
        top.scatter_reduce_(1, cell, z, reduce="amax")
        mask = top[:, :1200].isfinite()
        channel = torch.stack(
            ((top[:, :1200] + 1.0).masked_fill(~mask, 0.0), mask.float()), 1
        )
        if rgb is not None:
            # Mean RGB of points within 2 cm of each cell's topmost observation.
            # Do not mix obstacle fronts with background pixels in the same cell.
            idx = cell.masked_fill(z < top.gather(1, cell) - 0.02, 1200)
            color = d.new_zeros((n, 1201, 3))
            color.scatter_reduce_(
                1,
                idx.unsqueeze(-1).expand(-1, -1, 3),
                rgb.reshape(n, -1, 3).nan_to_num(),
                reduce="mean",
                include_self=False,
            )
            channel = torch.cat((channel, color[:, :1200].transpose(1, 2)), 1)
        return channel.view(n, -1, 40, 30)

    def project(self, rgb, depth, gravity, neck):
        """Live BxHxWx3 RGB [0,1], BxHxW depth metres, unit down and yaw/pitch radians.

        Use registered images at the configured resolution. Multiply normalized
        BotLab depth by 3 before calling. Supply gravity and encoders at capture.
        """
        if depth.shape[1:] != (self.height, self.width) or rgb.shape != (
            *depth.shape,
            3,
        ):
            raise ValueError("Expected registered RGB-D matching the configured camera")
        level = _level(gravity)
        origin, axes = self.head_pose(neck)
        return self._grid(
            rgb, depth, self.rays, (level @ origin[..., None]).squeeze(-1), level @ axes
        )

    def _render(self, center, rotation, rays, boxes, occluders):
        # Ray t is depth, since in the optical frame ray.z = 1.
        n = len(center)
        direction = rays @ rotation.transpose(1, 2)
        dz = direction[:, :, 2]
        floor = (0.0001 - center[:, 2:3]) / dz.clamp_max(-1.0e-7)
        uv = center[:, None, :2] + direction[:, :, :2] * floor[..., None]
        uv[:, :, 0] = (uv[:, :, 0] - 3.0) / 5.2
        uv[:, :, 1] /= 3.2
        depth = floor.masked_fill(
            (dz >= 0) | (floor < 0.05) | (floor >= 3) | (uv.abs() > 1).any(-1), 3.0
        )
        if self._texture is None:
            # Prefilter to approximately a pixel's footprint on the near floor.
            with Image.open(ASSETS / "carpet.png") as im:
                image = im.convert("RGB").resize((768, 512), Image.Resampling.BOX)
                tex = torch.from_numpy(np.array(image)).to(self.device).float() / 255.0
            self._texture = tex.permute(2, 0, 1).unsqueeze(0)
        rgb = (
            F.grid_sample(self._texture, uv.unsqueeze(0), align_corners=False)
            .squeeze(0)
            .permute(1, 2, 0)
        )
        inv = torch.where(direction.abs() < 1.0e-8, 1.0e-8, direction).reciprocal()
        # Slab intersections with each square box, nearest hit wins.
        for b in boxes.unbind(1):
            half = torch.stack((b[:, 2], b[:, 2], b[:, 3] * 0.5), 1)
            delta = torch.stack((b[:, 0], b[:, 1], half[:, 2]), 1) - center
            mid = delta[:, None] * inv
            extent = half[:, None] * inv.abs()
            near = (mid - extent).amax(-1)
            far = (mid + extent).amin(-1)
            front = (
                (near >= 0.05)
                & (near <= far)
                & (near < depth)
                & (b[:, 2:3] > 0)
                & (b[:, 3:4] > 0)
            )
            depth = torch.where(front, near, depth)
            rgb = torch.where(front[..., None], b[:, None, 4:7], rgb)
        if occluders is not None and occluders.shape[1]:
            # Sphere proxies attached to the arms/legs. Near-body intersections
            # under 30 cm are invalid but still occlude more distant pixels.
            length = direction.square().sum(-1)
            for body in occluders.unbind(1):
                offset = body[:, :3] - center
                dot = (direction * offset[:, None]).sum(-1)
                disc = dot.square() - length * (
                    offset.square().sum(1, keepdim=True) - body[:, 3:4].square()
                )
                t = (dot - disc.clamp_min(0).sqrt()) / length
                hit = (disc > 0) & (t > 0) & (t < depth)
                depth = torch.where(hit, t, depth)
                rgb = torch.where(hit[..., None], 0.75, rgb)
        return rgb.masked_fill((depth >= 3.0)[..., None], 0.0).reshape(
            n, self.height, self.width, 3
        ), depth.reshape(n, self.height, self.width)

    def render(self, pos, rot, neck, boxes, occluders=None):
        """Simulator-only clean RGB-D. boxes[...,7] = (x,y,halfwidth,height,r,g,b)."""
        origin, axes = self.head_pose(neck)
        return self._render(
            pos + (rot @ origin[..., None]).squeeze(-1),
            rot @ axes,
            self.rays,
            boxes,
            occluders,
        )

    def reset(self, ids):
        """Mark episode boundaries before the next batch of observe() calls."""
        if self.size:
            self.fresh[ids] = True
            self.params[ids] = torch.rand(len(ids), 20, device=self.device) * 2 - 1
            self.field[ids] = 0.0
            self.patches[ids] = 0.0

    def _allocate(self, n):
        self.size = n
        self.params = torch.rand(n, 20, device=self.device) * 2 - 1
        self.field = torch.zeros(n, 1, 5, 8, device=self.device)
        self.patches = torch.zeros_like(self.field)
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.device)
        self.history = torch.zeros(n, 4, 5, 40, 30, device=self.device)
        self.previous = torch.zeros(n, 3, 4, device=self.device)
        self.index = torch.arange(n, device=self.device)

    def _noise(self, depth):
        # LoNG S6 disparity model, with the reference implementation's
        # 12 cm virtual stereo baseline (not a measured Pi hardware parameter).
        image = depth[:, None]
        edge = -F.max_pool2d(-image, 3, 1, 1)
        image = torch.where(
            (image - edge > 0.15) & (torch.rand_like(image) < 0.2), edge, image
        )
        self.params[:, 15].add_(torch.randn_like(self.params[:, 15]) * 0.005).clamp_(
            -1.0, 1.0
        )
        self.field.mul_(0.95).add_(torch.randn_like(self.field), alpha=0.0156)
        self.patches = torch.where(
            torch.rand_like(self.field) < 0.012,
            torch.rand_like(self.field),
            self.patches,
        )
        patch = F.interpolate(self.patches, (self.height, self.width), mode="nearest")
        delta = F.interpolate(
            self.field, (self.height, self.width), mode="bilinear", align_corners=False
        )
        delta += torch.where(patch > 0.93, (patch - 0.965) * 4.28, 0.0)
        disparity = (
            self.focal * 0.12 / image.clamp_min(0.01)
            + delta
            + self.params[:, 15, None, None, None] * 0.02
        )
        invalid = (
            (patch > 0.985)
            | (torch.rand_like(image) < 0.02)
            | (image >= 3.0)
            | (image < 0.3)
        )
        return (
            (self.focal * 0.12) / (disparity * 32).round().clamp_min(1) * 32
        ).masked_fill(invalid, 0.0)[:, 0]

    @torch.no_grad()
    def observe(
        self,
        pos,
        rot,
        neck,
        boxes,
        randomize=True,
        occluders=None,
        *,
        gravity_obs=None,
        neck_obs=None,
    ):
        """Batch simulation at 50 Hz. Return RGB-D actor and clean depth critic grids.

        For consistent attitude/encoder noise, pass noisy gravity_obs and neck_obs
        used in proprioception. Actor images already include 0-3 frames of delay.
        """
        gravity = -rot[:, 2]
        if not randomize:
            rgb, d = self.render(pos, rot, neck, boxes, occluders)
            grid = self.project(rgb, d, gravity, neck)
            return grid, grid[:, :2]
        n = len(pos)
        if self.size != n:
            self._allocate(n)
        a = self.params
        rays = F.pad(
            (self.uv + a[:, None, :2]) / (self.focal * (1.0 + 0.05 * a[:, None, 2:3])),
            (0, 1),
            value=1,
        )
        origin, axes = self.head_pose(neck)
        origin = origin + 0.01 * a[:, 3:6]
        axes = axes @ _rot(*(a[:, 6:9] * math.radians(1.5)).unbind(1))
        rgb, d = self._render(
            pos + (rot @ origin[..., None]).squeeze(-1),
            rot @ axes,
            rays,
            boxes,
            occluders,
        )
        level = _level(gravity)
        clean = self._grid(
            None, d, rays, (level @ origin[..., None]).squeeze(-1), level @ axes
        )
        measured = (
            neck_obs
            if neck_obs is not None
            else neck + 0.015 * a[:, 16:18] + torch.randn_like(neck) * 0.01
        )
        attitude = (
            gravity_obs
            if gravity_obs is not None
            else gravity + torch.randn_like(gravity) * 0.01
        )
        origin, axes = self.head_pose(measured)
        level = _level(attitude)
        pose = torch.cat(
            (
                level @ axes @ _rot(*(a[:, 9:12] * math.radians(1.5)).unbind(1)),
                level @ (origin + 0.01 * a[:, 12:15])[..., None],
            ),
            2,
        )
        prev = torch.where(self.fresh[:, None, None], pose, self.previous)
        self.previous = pose
        rgb = (
            rgb * (1 + 0.23 * a[:, 18, None, None, None])
            + torch.randn_like(rgb) * 0.015
        ).clamp_(0.0, 1.0)
        grid = self._grid(rgb, self._noise(d), self.rays, prev[:, :, 3], prev[:, :, :3])
        self.history = self.history.roll(1, 1)
        self.history[:, 0] = grid
        self.history = torch.where(
            self.fresh[:, None, None, None, None], grid[:, None], self.history
        )
        self.fresh.fill_(False)
        delay = ((a[:, 19] + 1) * 2).long().clamp_(0, 3)
        return self.history[self.index, delay], clean
