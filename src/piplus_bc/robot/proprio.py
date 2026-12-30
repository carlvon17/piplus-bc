"""Batched FK + IMU dead reckoning. No root position, scene or yaw sensor."""

import math

import torch
from torch.nn.functional import normalize


def rotate(angle, xy):
    c, s = angle.cos(), angle.sin()
    x, y = xy.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y), -1)


def goal_features(delta, error):
    distance = delta.norm(dim=-1, keepdim=True)
    return torch.cat(
        (
            delta / (distance.square() + 0.01).sqrt(),
            distance.log1p(),
            error[:, None].cos(),
            error[:, None].sin(),
            # A lap and a stop have identical wrapped poses. Keep the commanded
            # turn count, reduced only by integrated IMU yaw on the actor side.
            error[:, None] / math.tau,
        ),
        -1,
    )


def foot_kinematics(q, down, yaw):
    """Sole centre, forward and lateral axes, expressed in the start frame."""
    up = -down
    cy, sy = yaw.cos(), yaw.sin()
    cp = up[:, 1:].norm(dim=-1).clamp_min(0.02)
    sp = -up[:, 0]
    sr, cr = up[:, 1] / cp, up[:, 2] / cp
    x = torch.stack((cy * cp, sy * cp, -sp), 1)[:, None]
    y = torch.stack((cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, cp * sr), 1)[
        :, None
    ]
    z = torch.stack((cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr), 1)[
        :, None
    ]
    p = torch.cat((-0.0815 * y, 0.0815 * y), 1) - 0.0435 * z
    angles = q[:, :12].reshape(-1, 2, 6, 1)
    cos, sin = angles.cos().unbind(2), angles.sin().unbind(2)

    def turn(a, b, i):
        return a * cos[i] + b * sin[i], b * cos[i] - a * sin[i]

    z, x = turn(z, x, 0)
    y, z = turn(y, z, 1)
    p = p - 0.00035 * x - 0.0924 * z
    x, y = turn(x, y, 2)
    p = p - 0.05 * z
    z, x = turn(z, x, 3)
    p = p - 0.14 * z
    z, x = turn(z, x, 4)
    p = p + 0.051 * x
    y, z = turn(y, z, 5)
    return p - 0.05 * z - 0.0272 * x, x, y


class Estimator:
    def __init__(self, n, device):
        self.last = torch.zeros((n, 2, 3, 3), device=device)
        self.ready = torch.zeros(n, device=device, dtype=torch.bool)
        self.yaw = torch.zeros(n, device=device)
        self.rate = torch.zeros_like(self.yaw)
        self.velocity = torch.zeros(n, 3, device=device)
        self.xy = torch.zeros(n, 2, device=device)
        self.goal = torch.zeros(n, 3, device=device)

    def reset(self, ids, relative_goal):
        self.goal[ids] = relative_goal
        for x in (self.ready, self.yaw, self.rate, self.velocity, self.xy):
            x[ids] = 0

    def update(self, gravity, gyro, q):
        # Inputs are body-frame IMU readings and the 22 joint encoders only.
        down = normalize(gravity, dim=-1)
        rate = -(gyro[:, 1:] * down[:, 1:]).sum(1) / down[:, 1:].square().sum(
            1
        ).clamp_min(0.02)
        self.yaw += 0.01 * (rate + self.rate) * self.ready
        self.rate.copy_(rate)
        foot = foot_kinematics(q, down, self.yaw)
        old, x0, y0 = self.last.unbind(2)
        p, x, y = foot
        # Support foot selection from sole heights and velocity continuity.
        u = (-0.7 * (x[..., 2:] + x0[..., 2:])).clamp(-0.077, 0.077)
        v = (-0.3 * (y[..., 2:] + y0[..., 2:])).clamp(-0.025, 0.025)
        delta = old - p + u * (x0 - x) + v * (y0 - y)
        h = 0.5 * (
            old[..., 2]
            + p[..., 2]
            - 0.077 * (x[..., 2] + x0[..., 2]).abs()
            - 0.025 * (y[..., 2] + y0[..., 2]).abs()
        )
        cost = (h - h.amin(1, keepdim=True)) / 0.004 + (
            (delta[..., :2] - 0.02 * self.velocity[:, None, :2]) / 0.006
        ).square().sum(-1)
        support = (-cost).softmax(1)
        vel = (delta * support[..., None]).sum(1).clamp(-0.03, 0.03) * 50
        self.velocity.lerp_(vel, 0.32)
        self.velocity *= self.ready[:, None]
        self.xy += 0.02 * self.velocity[:, :2]
        self.last.copy_(torch.stack(foot, 2))
        self.ready.fill_(True)
        body_v = torch.cat(
            (rotate(-self.yaw, self.velocity[:, :2]), self.velocity[:, 2:]), -1
        )
        rel = rotate(-self.yaw, self.goal[:, :2] - self.xy)
        return body_v, goal_features(rel, self.goal[:, 2] - self.yaw)
