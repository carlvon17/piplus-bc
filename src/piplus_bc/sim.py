"""Training physics. CPU MuJoCo and the pinned mjlab/MuJoCo Warp backend."""

import os

import numpy as np
import torch

from piplus_bc.robot.course import sole_points
from piplus_bc.robot.model import EFFORT, KD, KP, LIMITS

from .course import EDITION
from .geometry import foot_margins, sole_samples
from .physics import Simulation, compact_xml


def judge(x, stat, goal, far, elapsed, held, budget):
    """Vectorized equivalent of the independent CPU course referee."""
    hit = stat[:, 1] >= 0
    outside = stat[:, 0] < 0 if EDITION == "v4" else stat[:, 0] <= 0
    w, a, b, c = x[:, 3:7].unbind(-1)
    yaw = torch.atan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c))
    rzz = 1 - 2 * (a * a + b * b)
    fall = (x[:, 2] < 0.23) | (rzz < 0.70) | ~torch.isfinite(x).all(-1)
    stable = (
        ~(hit | outside | fall)
        & (stat[:, 12] < far)
        & ((x[:, :2] - goal[:, :2]).norm(dim=1) <= 0.10)
        & ((yaw - goal[:, 2]).cos() >= 0.9659258262890683)
        & (rzz >= 0.9)
        & (x[:, 29:32].norm(dim=1) <= 0.12)
        & (x[:, 32:35].norm(dim=1) <= 0.65)
    )
    held = (held + 1) * stable.long()
    code = torch.where(
        hit,
        2,
        torch.where(
            outside,
            3,
            torch.where(
                fall, 4, torch.where(held >= 25, 1, (elapsed >= budget).long() * 5)
            ),
        ),
    )
    return code, held


class Cpu:
    def __init__(self, n, dt=0.001, workers=None):
        self.sim = Simulation(n, dt=dt, workers=workers)
        self.dt = dt
        self.device = "cpu"
        self.n = n

    def reset(self, ids, state, boxes, friction=None):
        for i, (idx, x, b) in enumerate(
            zip(ids.tolist(), state.numpy(), boxes.numpy(), strict=True)
        ):
            self.sim.reset(
                idx,
                b[b[:, 0] > 0],
                x,
                friction=1.0 if friction is None else float(friction[i]),
            )

    def step(self, target):
        x, stats = self.sim.step(target.detach().contiguous().numpy())
        return torch.from_numpy(x).float(), torch.from_numpy(stats).float()


class Warp:
    """One batched scene. Only obstacle sizes/poses and friction differ by world."""

    def __init__(self, n, dt=0.005, device="cuda:0"):
        os.environ.setdefault("MJLAB_WARP_QUIET", "1")
        import mujoco as mj
        import warp as wp
        from mjlab.sim import Simulation as LabSim
        from mjlab.sim import SimulationCfg
        from mjlab.sim.sim import MujocoCfg

        self.n = n
        self.dt = dt
        self.device = device
        self.steps = round(0.02 / dt)
        self.wp = wp
        if abs(self.steps * dt - 0.02) > 1e-9:
            raise ValueError("Control period must be divisible by timestep")
        m = mj.MjModel.from_xml_string(compact_xml())
        cfg = SimulationCfg(
            nconmax=64,
            njmax=256,
            mujoco=MujocoCfg(
                integrator="euler",
                timestep=dt,
                iterations=24,
                ls_iterations=32,
                cone="pyramidal",
            ),
        )
        s = LabSim(num_envs=n, cfg=cfg, model=m, device=device)
        s.expand_model_fields(
            ("body_pos", "geom_rbound", "geom_aabb", "geom_friction", "geom_size")
        )
        self.sim = s
        self.m = m
        self.box_bodies = [m.body(f"hb_obstacle_{i:02d}").id for i in (1, 2, 3)]
        self.box_geoms = [m.geom(f"hb_obstacle_geom_{i:02d}").id for i in (1, 2, 3)]
        self.floor = m.geom("hb_carpet_collision").id
        self.feet = torch.tensor(
            [m.body(f"{a}_ankle_roll_link").id for a in ("r", "l")], device=device
        )
        self.sole = sole_samples(sole_points(torch.device(device), torch.float32))
        for name, v in (("kp", KP), ("kd", KD), ("torque", EFFORT), ("limits", LIMITS)):
            setattr(self, name, torch.tensor(v, device=device, dtype=torch.float32))
        np.testing.assert_allclose(m.actuator_ctrlrange, np.stack((-EFFORT, EFFORT), 1))
        np.testing.assert_allclose(m.jnt_range[1:], LIMITS)
        self.contact_index = torch.arange(s.wp_data.naconmax, device=device)
        self.qpos = wp.to_torch(s.wp_data.qpos)
        self.qvel = wp.to_torch(s.wp_data.qvel)
        self.ctrl = wp.to_torch(s.wp_data.ctrl)
        self.xpos = wp.to_torch(s.wp_data.xpos)
        self.geom_xpos = wp.to_torch(s.wp_data.geom_xpos)
        self.xmat = wp.to_torch(s.wp_data.xmat)
        self.contacts = wp.to_torch(s.wp_data.contact.geom)
        self.world_ids = wp.to_torch(s.wp_data.contact.worldid)
        self.contact_dist = wp.to_torch(s.wp_data.contact.dist)
        self.nacon = wp.to_torch(s.wp_data.nacon)
        self.fields = {
            name: wp.to_torch(getattr(s.wp_model, name)) for name in s.expanded_fields
        }
        self.last_set = torch.full((n, 3, 4), -1.0, device=device)
        self.sim.reset()

    @torch.no_grad()
    def reset(self, ids, state, boxes, friction=None):
        if ids.numel() == 0:
            return
        with self.wp.ScopedStream(
            self.wp.stream_from_torch(torch.cuda.current_stream())
        ):
            self.sim.reset(ids)
            self.qpos[ids] = state[:, :29]
            self.qvel[ids] = state[:, 29:]
            center = boxes[:, :, :3].clone()
            center[:, :, 2] = boxes[:, :, 3] * 0.5
            half = torch.stack((boxes[:, :, 2], boxes[:, :, 2], center[:, :, 2]), -1)
            # No yaw change. All physical obstacle footprints are squares.
            f = self.fields
            for i, (b, g) in enumerate(zip(self.box_bodies, self.box_geoms)):
                f["body_pos"][ids, b] = center[:, i]
                # Warp skips the forward update for static geoms. Body movement
                # alone would leave colliders on the template's original lane.
                self.geom_xpos[ids, g] = center[:, i]
                f["geom_size"][ids, g] = half[:, i]
                f["geom_aabb"][ids, g, 1] = half[:, i]
                f["geom_rbound"][ids, g] = half[:, i].norm(dim=1)
            f["geom_friction"][ids, self.floor, 0] = (
                1.0 if friction is None else friction
            )
            self.last_set[ids] = boxes[:, :, :4]

    def _observe(self, stats):
        g, h = self.contacts.unbind(1)
        valid = (self.contact_index < self.nacon[0]) & (self.contact_dist <= 0)
        obstacle = (g == self.box_geoms[0]) | (h == self.box_geoms[0])
        for bid in self.box_geoms[1:]:
            obstacle |= (g == bid) | (h == bid)
        stats[:, 1].scatter_reduce_(
            0,
            self.world_ids.long().clamp(0, self.n - 1),
            (valid & obstacle).float() * 2.0 - 1.0,
            reduce="amax",
        )
        rot = self.xmat.index_select(1, self.feet)
        pos = self.xpos.index_select(1, self.feet)
        # For this straight, the sole capsules can be inspected in parallel.
        foot = self.sole @ rot.transpose(-1, -2) + pos[:, :, None]
        margin = foot_margins(foot)
        stats[:, 0] = torch.minimum(stats[:, 0], margin.amax(-1))
        stats[:, 10:12] = margin
        stats[:, 12] = foot[..., 0].amax((-1, -2)) + 0.01

    @torch.no_grad()
    def step(self, target):
        with self.wp.ScopedStream(
            self.wp.stream_from_torch(torch.cuda.current_stream())
        ):
            ref = target.clamp(self.limits[:, 0], self.limits[:, 1])
            stats = torch.zeros(self.n, 24, device=self.device)
            stats[:, 0] = 1.0
            stats[:, 1] = -1.0
            for k in range(self.steps):
                self.ctrl.copy_(
                    (
                        (ref - self.qpos[:, 7:]) * self.kp - self.kd * self.qvel[:, 6:]
                    ).clamp(-self.torque, self.torque)
                )
                self.sim.step()
                if k > 0:
                    self._observe(stats)
            self.sim.forward()
            self._observe(stats)
            stats[:, 22] = self.xmat[:, 1, 2, 2]
            return torch.cat([self.qpos, self.qvel], 1), stats


def simulator(n, device, dt=None):
    if str(device).startswith("cuda"):
        return Warp(n, dt or 0.005, device)
    if str(device) == "cpu":
        return Cpu(n, dt or 0.001)
    raise ValueError("Use cpu or cuda:0")
