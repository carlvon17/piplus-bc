"""Depth grid and confidence-gated straight lane measurements for Pi Plus Pro.

The simulator renders the supplied carpet and obstacles at the current head
pose. Camera.project is shared with live inference. Only this deterministic
preprocessor sees luminance. Neither a color image nor scene geometry enters
the observation. Temporal filtering and sensor delay belong to the caller.
"""

import math

import torch
from torch.nn import functional as F

from piplus_bc.robot.vision import Vision, _level

LOOK = 0.40
LANE_WIDTH = 0.50
BINS = 20


def _guard(offset, heading, support, valid):
    """P1. Reject inconsistent pairs, never reconstruct a missing boundary."""
    angle = (heading[:, 0] - heading[:, 1]).abs()
    spacing = (offset[:, 0] - offset[:, 1]) * heading.mean(1).cos()
    conflict = (angle > math.radians(5)) | ((spacing - LANE_WIDTH).abs() > 0.02)
    reject = valid.all(1) & conflict
    return valid & (~reject[:, None] | (0.8 * support > support.flip(1)))


def _fit(u, v, weight):
    """Weighted least squares for each side, centered in the lookahead frame."""
    norm = weight.sum(-1, keepdim=True).clamp_min(1)
    w = weight / norm
    x = (w * u).sum(-1, keepdim=True)
    y = (w * v).sum(-1, keepdim=True)
    var = (w * (u - x).square()).sum(-1, keepdim=True)
    slope = (w * (u - x) * (v - y)).sum(-1, keepdim=True) / var.clamp_min(1e-6)
    offset = y - slope * x
    return offset.squeeze(-1), slope.squeeze(-1), (v - offset - slope * u).abs()


def _lines(gray, depth, points):
    """Fit two lines to bright near-floor samples, vectorized over all cameras."""
    n = gray.shape[0]
    intensity = gray.flatten(1).nan_to_num()
    d = depth.flatten(1)
    x, y, z = points.unbind(-1)
    # A rough height band selects plausible ground from the body's level frame.
    # Estimate the plane per observation, independently of simulated root height.
    floor = (d > 0.20) & (d < 2.0) & (z > -0.46) & (z < -0.25)
    height = z.masked_fill(~floor, 0).sum(1, keepdim=True) / floor.sum(
        1, keepdim=True
    ).clamp_min(1)
    floor &= (z - height).abs() < 0.018
    # Bright side panels of the boxes reach down to the floor. Drop a narrow
    # band around depth-confirmed protrusions before testing stripe contrast.
    raised = ((z - height > 0.012) & (d > 0.2) & (d < 2)).view_as(depth)
    floor &= F.max_pool2d(raised.float()[:, None], 5, 1, 2)[:, 0].flatten(1) == 0
    count = floor.sum(1, keepdim=True)
    background = intensity.masked_fill(~floor, 0).sum(
        1, keepdim=True
    ) / count.clamp_min(1)
    stripe = (
        floor
        & (count >= 32)
        & (intensity > 1.24 * background)
        & (x > 0.20)
        & (x < 0.70)
        & (y.abs() > 0.03)
        & (y.abs() < 0.65)
    )
    # Each 25 mm forward bin gets one vote. Prevent a close, occluded stripe
    # dominating a fit simply because it spans many more camera pixels.
    index = ((x - 0.20) * 40).long().clamp_(0, BINS - 1) + (y < 0).long() * BINS
    # Spread discarded pixels over 32 dummy buckets to avoid one heavily
    # contended atomic address for each camera.
    discard = torch.arange(index.shape[1], device=index.device) % 32 + 2 * BINS
    index = torch.where(stripe, index, discard)
    sample = torch.stack((x - LOOK, y, stripe.float()), -1)
    bins = depth.new_zeros((n, 2 * BINS + 32, 3))
    bins.scatter_add_(1, index[..., None].expand_as(sample), sample)
    sx, sy, points_per_bin = bins[:, : 2 * BINS].view(n, 2, BINS, 3).unbind(-1)
    u = sx / points_per_bin.clamp_min(1)
    v = sy / points_per_bin.clamp_min(1)
    occupied = points_per_bin > 0
    _, _, residual = _fit(u, v, occupied.float())
    # One robust re-fit, with bounded influence of isolated white pixels.
    weight = occupied.float() * (0.012 / residual.clamp_min(0.012)).square()
    offset, slope, residual = _fit(u, v, weight)
    inliers = occupied & (residual < 0.014)
    support = inliers.float().sum(-1)
    spread = u.masked_fill(~inliers, -1).amax(-1) - u.masked_fill(~inliers, 1).amin(-1)
    closest = u.abs().masked_fill(~inliers, 1).amin(-1)
    heading = slope.atan()
    valid = (
        (support >= 4)
        & (support >= 0.6 * occupied.float().sum(-1))
        & (spread > 0.08)
        & (closest <= 0.10)
        & (slope.abs() < 1)
        & (offset.abs() < 0.65)
    )
    # A stripe crossing the forward axis can split across both groups. Reject
    # side assignments inconsistent at the torso rather than swapping sides.
    base = offset - slope * LOOK
    valid &= torch.stack((base[:, 0] >= -0.02, base[:, 1] <= 0.02), 1)
    valid = _guard(offset, heading, support, valid)
    error = (residual * inliers).sum(-1) / support.clamp_min(1)
    confidence = (support / 10).clamp_max(1) * (1 - error / 0.014).clamp(0, 1)
    measurement = torch.stack((offset, heading, confidence, valid.float()), dim=-1)
    return measurement.masked_fill(~valid[..., None], 0)


class Camera:
    """Stateless camera for interleaved simulator and imagined batches."""

    def __init__(self, device, width=72, height=54):
        self.vision = Vision(device, width, height)
        self.width, self.height = width, height
        self.luma = torch.tensor([0.299, 0.587, 0.114], device=device)

    @torch.no_grad()
    def project(self, gray, depth, gravity, neck):
        """Registered B×H×W intensity and metric optical depth, down in body frame,
        neck [yaw, pitch] radians. Configure width/height to match the input.
        Returns height + mask [B,2,40,30] and [B,2,4] left/right lines, each
        [lateral metres at 0.40 m, heading radians, confidence, valid]. Missing
        lines are zero. No absolute pose, known box state or contact required.
        """
        if depth.shape[1:] != (self.height, self.width) or gray.shape != depth.shape:
            raise ValueError(
                "Expected registered single-channel intensity and metric depth"
            )
        depth = depth.float().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
        origin, axes = self.vision.head_pose(neck.float())
        level = _level(gravity.float())
        origin = (level @ origin[..., None]).squeeze(-1)
        axes = level @ axes
        rays = self.vision.rays
        grid = self.vision._grid(None, depth, rays, origin, axes)
        points = (rays * depth.flatten(1)[..., None]) @ axes.transpose(1, 2) + origin[
            :, None
        ]
        return grid, _lines(gray.float(), depth, points)

    @torch.no_grad()
    def observe(self, pos, rot, q, boxes, occluders=None, noise=True):
        """Render a synthetic measurement. Stop gradients at the camera boundary."""
        neck = q[:, -2:]
        gravity = -rot[:, 2]
        rgb, depth = self.vision.render(pos, rot, neck, boxes, occluders)
        gray = rgb @ self.luma
        if noise:
            # Sensor corruption is independent per frame. No persistent image
            # history here, since replay samples may come from unrelated episodes.
            a = torch.rand(len(pos), 1, 1, device=pos.device)
            gray = (gray * (0.8 + 0.4 * a) + 0.009 * torch.randn_like(gray)).clamp_(
                0, 1
            )
            gray = gray.masked_fill(a < 0.02, 0)
            near = -F.max_pool2d(-depth[:, None], 3, stride=1, padding=1)[:, 0]
            bleed = (depth - near > 0.15) & (torch.rand_like(depth) < 0.2)
            depth = torch.where(bleed, near, depth)
            drop = (depth < 0.30) | (depth >= 3.0) | (torch.rand_like(depth) < 0.02)
            depth = (
                depth + 0.005 * depth.square() * torch.randn_like(depth)
            ).masked_fill(drop, 0)
            neck = neck + 0.006 * torch.randn_like(neck)
            gravity = gravity + 0.006 * torch.randn_like(gravity)
        return self.project(gray, depth, gravity, neck)
