"""Sensor histories used by the physical rollout, imagination and frozen policy."""

import torch
from torch.nn.functional import normalize

from piplus_bc.onboard.observer import Observer
from piplus_bc.onboard.sensors import Camera
from piplus_bc.robot.proprio import Estimator


def proprio(gravity, gyro, q, dq, prev, rest):
    return torch.cat((gravity, gyro, q - rest, dq, prev), -1)


def relative_command(x, goal):
    from .geometry import matrix

    # Construct a one-time start command for an arbitrary training reset.
    R = matrix(x[:, 3:7])
    yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    dx, dy = (goal[:, :2] - x[:, :2]).unbind(1)
    return torch.stack(
        (
            dx * yaw.cos() + dy * yaw.sin(),
            dy * yaw.cos() - dx * yaw.sin(),
            torch.atan2((goal[:, 2] - yaw).sin(), (goal[:, 2] - yaw).cos()),
        ),
        1,
    )


class Sensors:
    """An image taken at t is delivered at t + lag, independently per robot.

    In physical and imagined batches the renderer supplies measurements only.
    Memory restoration includes the IMU integrator, transient occlusions and
    undelivered exposures. Only the newest 10 proprioceptive rows reach SVM.
    """

    names = ("history", "grid", "lines", "goal", "fresh", "clock", "lag", "queue")

    def __init__(self, n, device, terrain, rest, noise=True, camera=None, lag=0):
        self.device = device
        self.n = n
        self.rest = rest
        self.terrain = terrain
        self.camera = Camera(device) if camera is None else camera
        self.noise = noise
        self.max_lag = lag
        self.est = Estimator(n, device)
        self.rows = torch.arange(n, device=device)
        self.history = torch.zeros(n, 10, 72, device=device)
        self.grid = torch.zeros(n, 2, 40, 30, device=device)
        self.lines = torch.zeros(n, 2, 5, device=device)
        self.lines[:, :, 4] = 1
        self.goal = torch.zeros(n, 5, device=device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)
        self.clock = torch.zeros(n, dtype=torch.long, device=device)
        self.lag = torch.zeros_like(self.clock)
        self.queue = torch.zeros(n, lag, 29, device=device)

    @torch.no_grad()
    def reset(self, ids, command, lag=None):
        self.est.reset(ids, command)
        self.fresh[ids] = True
        self.grid[ids] = 0
        self.lines[ids] = 0
        self.lines[ids, :, 4] = 1
        self.goal[ids] = 0
        self.queue[ids] = 0
        self.clock[ids] = 0
        self.lag[ids] = (
            torch.randint(self.max_lag + 1, (len(ids),), device=self.device)
            if lag is None
            else lag
        )

    def snapshot(self):
        fields = {key: getattr(self, key) for key in self.names}
        fields.update({"est_" + k: v for k, v in vars(self.est).items()})
        return fields

    def restore(self, td):
        for key in self.names:
            setattr(
                self, key, td[key].float() if key in ("history", "grid") else td[key]
            )
        # In-place odometry updates must never edit replay or a graph input.
        for key in vars(self.est):
            setattr(self.est, key, td["est_" + key].clone())

    @torch.no_grad()
    def _observe(self, pose, boxes, frames):
        if frames is None:
            frames = self.terrain.frames(pose[:, :7], pose[:, 7:29])
        return self.camera.observe(
            pose[:, :3],
            frames[:, 0, :, :3],
            pose[:, 7:29],
            boxes,
            self.terrain.occluders(frames),
            noise=self.noise,
        )

    @torch.no_grad()
    def image(self, x, boxes, frames, begin=0, sparse=False):
        pose = x[:, :29]
        if self.max_lag:
            # Only the renderer can access queued world poses. Re-rendering a
            # captured pose uses the same scene for the entire episode.
            q = torch.cat((pose[:, None], self.queue), 1)
            pose = q[self.rows, self.lag]
            frames = None
            self.queue = q[:, : self.max_lag]
        due = (
            (self.clock >= self.lag)
            & ((self.clock - self.lag) % 2 == 0)
            & (self.rows >= begin)
        )
        if self.noise:
            due = due & (
                (torch.rand_like(self.goal[:, 0]) >= 0.05) | (self.clock == self.lag)
            )
        if sparse:
            ids = due.nonzero().flatten()
            lines = self.lines.new_zeros(self.n, 2, 4)
            if len(ids):
                grid, measure = self._observe(
                    pose[ids], boxes[ids], None if frames is None else frames[ids]
                )
                self.grid[ids] = grid
                lines[ids] = measure
            return lines
        # Static shapes during CUDA graph capture. Motion-only rows do not
        # require camera updates when they cannot enter a later visual rollout.
        ids = slice(begin, None)
        grid, measure = self._observe(
            pose[ids], boxes[ids], None if frames is None else frames[ids]
        )
        kept = torch.where(due[ids, None, None, None], grid, self.grid[ids])
        self.grid = torch.cat((self.grid[:begin], kept), 0) if begin else kept
        lines = measure.masked_fill(~due[ids, None, None], 0.0)
        return torch.cat((self.lines[:begin, :, :4] * 0, lines), 0) if begin else lines

    def update(
        self,
        x,
        prev,
        boxes=None,
        frames=None,
        *,
        begin=0,
        sparse=False,
        measurement=None,
    ):
        from .geometry import matrix

        gravity = -matrix(x[:, 3:7])[:, 2]
        gyro = x[:, 32:35]
        q = x[:, 7:29]
        dq = x[:, 35:]
        if self.noise:
            gravity = normalize(gravity + 0.005 * torch.randn_like(gravity), dim=1)
            gyro = gyro + 0.015 * torch.randn_like(gyro)
            q = q + 0.002 * torch.randn_like(q)
            dq = dq + 0.04 * torch.randn_like(dq)
        self.read(
            gravity, gyro, q, dq, prev, x, boxes, frames, begin, sparse, measurement
        )

    def read(
        self,
        gravity,
        gyro,
        q,
        dq,
        prev,
        x=None,
        boxes=None,
        frames=None,
        begin=0,
        sparse=False,
        measurement=None,
    ):
        row = proprio(gravity, gyro, q, dq, prev, self.rest)
        self.history = torch.where(
            self.fresh[:, None, None],
            row[:, None],
            torch.cat((self.history[:, 1:], row[:, None]), 1),
        )
        with torch.no_grad():
            velocity, goal = self.est.update(
                gravity.detach(), gyro.detach(), q.detach()
            )
            self.goal = goal[:, :5]
            if measurement is None and x is not None:
                lines = self.image(x, boxes, frames, begin, sparse)
            elif measurement is not None:
                self.grid, lines = measurement
            else:
                lines = None
            Observer.update_lines(self, lines, velocity, gyro)
            self.clock = self.clock + 1
            self.fresh = torch.zeros_like(self.fresh)

    def observation(self, motion, critic=None):
        from tensordict import TensorDict

        fields = {
            "history": self.history,
            "goal_motion": motion,
            "goal_vision": torch.cat(
                (self.grid.flatten(1), self.lines.flatten(1), self.goal), 1
            ),
        }
        if critic is not None:
            fields["critic"] = critic
        return TensorDict(fields, batch_size=[self.n], device=self.device)
