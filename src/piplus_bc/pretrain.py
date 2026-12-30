"""V4 supervised initialization and refinement from closed-loop teacher examples."""

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import torch
from supervisualmimic.learners.learner_utils import (
    CapturedUpdate,
    _optimize_step,
    build_optimizers,
    graph_state,
)

from piplus_bc.onboard.model import motor_spec

from .checkpoint import save_atomic, validate_bundle
from .demonstrations import Examples, Tutor
from .evaluate import check_stage
from .feedback import Feedback
from .geometry import matrix
from .learning import Config, VisualController, make_actor
from .motions import Bank
from .reference import DATA, digest, model_id, write_json
from .sensors import proprio
from .sim import simulator


@torch.no_grad()
def initialize_moments(bank, actor, motor):
    """Set initial scales from measured movements, including real commands."""
    actor.train()
    for indices in torch.arange(len(bank.state), device=bank.device).split(4096):
        x = bank.state[indices]
        ids = torch.searchsorted(bank.last, indices)
        t = indices - bank.begin[ids]
        prev = bank.action[(indices - 1).clamp_min(0)] * (t != 0)[:, None]
        obs = proprio(
            -matrix(x[:, 3:7])[:, 2],
            x[:, 32:35],
            x[:, 7:29],
            x[:, 35:],
            prev,
            motor.rest,
        )
        actor.obs_normalizer.update(obs)
        actor.goal_normalizers["motion"].update(bank.motion(ids, t, x[:, :7]))


class Imitation:
    def __init__(self, cfg, actor, lr=0.0002, ema=0.03, weight=1.0):
        self.actor = actor
        self.online = list(actor.parameters())
        self.ema = deepcopy(actor).eval().requires_grad_(False)
        self.average = list(self.ema.parameters())
        self.coeff = ema
        self.weight = weight
        self.scale = torch.tensor(
            [0.055] * 12 + [0.12, 0.05, 0.05, 0.05] * 2 + [0.05, 0.05],
            device=cfg.device,
        )
        self.opts = build_optimizers([actor], lr, betas=(0.9, 0.95), device=cfg.device)
        self.update = (
            CapturedUpdate(self._update, self._state) if cfg.capture else self._update
        )

    def _state(self):
        return graph_state([self.actor, self.ema], self.opts)

    def _update(self, batch):
        self.actor.train()
        action = self.actor(batch)
        err = action - batch["label"]
        loss = (err / self.scale).square().mean() * self.weight
        bc = self.actor.auxiliary_loss().mean()
        grad = _optimize_step(self.opts, loss + bc, self.online, 1.0, 0.1)
        with torch.no_grad():
            torch._foreach_lerp_(self.average, self.online, self.coeff)
            motion, vision = err.abs().chunk(2)
            return {
                "loss": loss.detach(),
                "latent": bc.detach(),
                "grad": grad,
                "motion_rad": motion.mean(),
                "vision_rad": vision.mean(),
                "leg_rad": vision[:, :12].mean(),
                "shoulder_rad": vision[:, 12:17:4].mean(),
            }


@torch.no_grad()
def moments(bank, examples, actor, motor):
    initialize_moments(bank, actor, motor)
    for ix in range(0, examples.count, 16):
        data = (
            examples.data["history"][ix : min(ix + 16, examples.count), :, -1]
            .flatten(0, 1)
            .float()
        )
        actor.obs_normalizer.update(data)
    # Lower bounds on scale prevent sub-milliradian encoder differences from
    # dominating actual leg motion. This has no effect on actuator ranges.
    minimum = torch.tensor(
        [0.02, 0.02, 0.01, 0.2, 0.2, 0.2] + [0.03] * 22 + [0.35] * 22 + [0.04] * 22,
        device=bank.device,
    )
    n = actor.obs_normalizer
    n._std.copy_(torch.maximum(n._std, minimum))
    n._var.copy_(n._std.square())


def train(args):
    cfg = Config(
        n=args.n,
        imag_batch=args.batch,
        max_lag=args.max_lag,
        seed=args.seed,
        dt=args.dt,
    )
    start = time.monotonic()
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    path = args.run
    path.mkdir(parents=True, exist_ok=False)
    write_json(
        path / "config.json",
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    log = (path / "metrics.jsonl").open("w", buffering=1)
    bank = Bank(cfg.device)
    force = Feedback(bank, args.table)
    sim = simulator(cfg.n, cfg.device, cfg.dt)
    tutor = Tutor(cfg, sim, bank, force)
    pool = Examples(bank, args.length, cfg.n)
    actor = make_actor(cfg)
    if args.init:
        state = torch.load(args.init, map_location="cpu", weights_only=True)
        validate_bundle(state)
        actor.load_state_dict(state["actor"])
        del state
    mix = tuple(args.mix)
    tutor.generate(
        pool,
        args.length,
        mix,
        args.noise,
        VisualController(actor).eval() if args.init and args.blend else None,
        args.blend,
    )
    if not args.init:
        moments(bank, pool, actor, tutor.m)
    learner = Imitation(cfg, actor, lr=args.lr, ema=args.ema, weight=args.weight)
    base = {
        "config": cfg.as_dict(),
        "motors": motor_spec(),
        "model": model_id(),
        "dataset": digest(DATA / "manifest.json"),
        "source": "feedback_initialization",
    }
    best = -1.0
    stage = 0
    passed = 0
    for i in range(1, args.steps + 1):
        stats = learner.update(pool.sample(args.batch))
        if i == 1 or i % args.log == 0:
            record = {
                "step": i,
                "wall": round(time.monotonic() - start, 3),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
                **{k: float(v) for k, v in stats.items()},
            }
            s = json.dumps(record, allow_nan=False)
            print(s, flush=True)
            print(s, file=log)
        if i % args.eval == 0 or i == args.steps:
            save = {**base, "step": i, "actor": learner.ema.state_dict()}
            save_atomic(save, path / "actor.pt")
            with torch.random.fork_rng(devices=[0]):
                ok = check_stage(learner.ema, stage, cfg.device, path, i)
            report = json.loads((path / f"dev_{i:06d}/summary.json").read_text())[
                "scores"
            ]
            score = stage * 1000 + sum(
                r["success"] + 3 * r["pairs"] - r["mean_goal_m"]
                for r in report.values()
            )
            if score > best:
                best = score
                save_atomic(save, path / "best.pt")
            passed = passed + 1 if ok else 0
            if passed >= 2 and stage < 3:
                passed = 0
                stage += 1
            if i < args.steps and args.refresh and i % args.refresh == 0:
                tutor.generate(
                    pool,
                    args.length,
                    mix,
                    args.noise,
                    VisualController(learner.ema).eval(),
                    min(args.max_blend, args.blend + 0.2 * i / args.refresh),
                )
    log.close()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--table", type=Path, required=True)
    a.add_argument("--init", type=Path)
    a.add_argument("--lr", type=float, default=0.00025)
    a.add_argument("--noise", type=float, default=0.025)
    a.add_argument("--n", type=int, default=768)
    a.add_argument("--length", type=int, default=840)
    a.add_argument("--dt", type=float, default=0.005)
    a.add_argument("--seed", type=int, default=261227)
    a.add_argument("--max-lag", type=int, default=0)
    a.add_argument("--mix", type=float, nargs=4, default=(0.35, 0.40, 0.10, 0.15))
    a.add_argument("--batch", type=int, default=1024)
    a.add_argument("--ema", type=float, default=0.03)
    a.add_argument("--weight", type=float, default=1.0)
    a.add_argument("--steps", type=int, default=5000)
    a.add_argument("--log", type=int, default=250)
    a.add_argument("--eval", type=int, default=1000)
    a.add_argument("--refresh", type=int, default=0)
    a.add_argument("--blend", type=float, default=0.0)
    a.add_argument("--max-blend", type=float, default=0.65)
    train(a.parse_args())
