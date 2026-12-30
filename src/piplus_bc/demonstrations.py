"""Optional training-only data from the same Pi authoring controller in physics.

The main SVM baseline never invokes this module. Only fresh physical histories
can be sampled. Labels are counterfactual targets at the observed state, not
the command after noise and not an additional observation at inference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from tensordict import TensorDict

from piplus_bc.onboard.model import Motors

from .feedback import Feedback
from .learning import Config
from .motions import Bank
from .sensors import Sensors
from .sim import judge, simulator


class Examples:
    """Rolling, step-major supervised training data. No trajectories are played at test time."""

    def __init__(self, bank, capacity, n):
        self.bank = bank
        self.capacity = capacity
        self.n = n
        self.count = 0
        self.at = 0
        self.data = None
        self.device = bank.device

    def insert(self, ids, t, x, sensors, target):
        fields = {
            "ids": ids,
            "elapsed": t,
            "aux": x[:, :7],
            "history": sensors.history,
            "goal_vision": torch.cat(
                (sensors.grid.flatten(1), sensors.lines.flatten(1), sensors.goal), 1
            ),
            "label": target - sensors.rest,
        }
        if self.data is None:
            self.data = {
                k: torch.empty(
                    (self.capacity, self.n, *v.shape[1:]),
                    device=self.device,
                    dtype=torch.float16 if k in ("history", "goal_vision") else v.dtype,
                )
                for k, v in fields.items()
            }
        for k, v in fields.items():
            self.data[k][self.at].copy_(v)
        self.count = min(self.count + 1, self.capacity)
        self.at = (self.at + 1) % self.capacity

    def sample(self, n):
        rows = torch.randint(self.n, (n,), device=self.device)
        ti = torch.randint(self.count, (n,), device=self.device)
        src = {k: v[ti, rows] for k, v in self.data.items()}
        src["goal_motion"] = self.bank.motion(src["ids"], src["elapsed"], src["aux"])
        return TensorDict(
            {
                "history": src["history"].float(),
                "goal_motion": src["goal_motion"],
                "goal_vision": src["goal_vision"].float(),
                "label": src["label"],
            },
            batch_size=[n],
            device=self.device,
        )


class Tutor:
    def __init__(self, cfg, sim, bank, feedback):
        self.cfg = cfg
        self.sim = sim
        self.bank = bank
        self.expert = feedback
        self.m = Motors().to(cfg.device)
        self.sensor = Sensors(
            cfg.n,
            cfg.device,
            bank.terrain,
            self.m.rest,
            noise=cfg.noise,
            lag=cfg.max_lag,
        )
        self.slots = torch.arange(cfg.n, device=cfg.device)
        self.ids = torch.zeros_like(self.slots)
        self.t = torch.zeros_like(self.slots)
        self.held = torch.zeros_like(self.slots)
        self.x = torch.zeros(cfg.n, 57, device=cfg.device)
        self.prev = torch.zeros(cfg.n, 22, device=cfg.device)
        self.noise = torch.zeros(cfg.n, 1, device=cfg.device)
        self.signal = torch.zeros_like(self.prev)
        self.beta = torch.zeros_like(self.noise)

    @torch.no_grad()
    def reset(self, idx, mix, noise, blend):
        if not len(idx):
            return
        bank = self.bank
        mid = bank.sample(len(idx), mix)
        self.ids[idx] = mid
        self.t[idx] = 0
        self.held[idx] = 0
        self.x[idx] = bank.state[bank.begin[mid]]
        self.prev[idx] = 0
        # Exercise multiple feedback gains, including clean trajectories.
        self.noise[idx] = torch.rand(len(idx), 1, device=self.cfg.device) * noise
        self.signal[idx] = 0.0
        self.beta[idx] = torch.rand(len(idx), 1, device=self.cfg.device) * blend
        friction = 1.0 + 0.16 * (torch.rand(len(idx), device=self.cfg.device) - 0.5)
        self.sim.reset(idx, self.x[idx], bank.boxes[mid], friction=friction)
        self.sensor.reset(idx, bank.command[mid])

    @torch.no_grad()
    def generate(self, pool, steps, mix, noise=0.022, net=None, blend=0.0, report=True):
        start = time.monotonic()
        self.reset(self.slots, mix, noise, blend)
        bank = self.bank
        counters = torch.zeros(4, 8, device=self.cfg.device)
        for j in range(steps):
            self.sensor.update(self.x, self.prev, bank.boxes[self.ids], sparse=True)
            index = bank.frame(self.ids, self.t)
            label = self.expert.target(self.ids, index, self.x)
            pool.insert(self.ids, self.t, self.x, self.sensor, label)
            mean = label
            if net is not None:
                policy = net(
                    self.sensor.history,
                    self.sensor.grid,
                    self.sensor.lines,
                    self.sensor.goal,
                )
                mean = torch.lerp(label, policy, self.beta)
            # Combine rapidly varying noise with smooth, sustained deviations.
            self.signal = 0.88 * self.signal + 0.475 * torch.randn_like(label)
            offset = self.noise * (0.7 * torch.randn_like(label) + 0.7 * self.signal)
            applied = (mean + offset).clamp(*self.m.limits.T)
            self.prev = applied - self.m.rest
            self.x, info = self.sim.step(applied)
            self.t += 1
            reason, self.held = judge(
                self.x,
                info,
                bank.goal[self.ids],
                bank.far[self.ids],
                self.t,
                self.held,
                bank.budget[self.ids],
            )
            err = (self.x[:, :3] - bank.state[bank.frame(self.ids, self.t), :3]).norm(
                dim=1
            )
            reason = torch.where(
                (reason == 0)
                & (
                    (err > 0.075)
                    | (self.t + bank.begin[self.ids] >= bank.last[self.ids])
                ),
                6,
                reason,
            )
            values = torch.stack(
                [(reason == i).float() for i in range(1, 7)]
                + [err, torch.ones_like(err)],
                1,
            )
            counters.index_add_(0, bank.counts[self.ids], values)
            self.reset((reason != 0).nonzero().flatten(), mix, noise, blend)
        rows = []
        for count, row in enumerate(counters.tolist()):
            if row[-1]:
                rows.append(
                    {
                        "boxes": count,
                        "outcomes": list(map(int, row[:6])),
                        "root_mm": 1000 * row[6] / row[-1],
                        "frames": int(row[-1]),
                    }
                )
        if report:
            print(
                json.dumps(
                    {
                        "seconds": round(time.monotonic() - start, 3),
                        "demonstrations": rows,
                    }
                ),
                flush=True,
            )
        return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--steps", type=int, default=810)
    p.add_argument("--noise", type=float, default=0.022)
    p.add_argument("--dt", type=float, default=0.005)
    args = p.parse_args()
    cfg = Config(n=args.n, dt=args.dt)
    torch.manual_seed(cfg.seed)
    bank = Bank(cfg.device)
    force = Feedback(bank, args.path)
    print("max_rad", force.verify(), flush=True)
    pool = Examples(bank, 32, cfg.n)
    tutor = Tutor(cfg, simulator(cfg.n, cfg.device, cfg.dt), bank, force)
    tutor.generate(pool, args.steps, (0.25, 0.25, 0.25, 0.25), args.noise)
    assert torch.isfinite(pool.sample(256)["goal_motion"]).all()
