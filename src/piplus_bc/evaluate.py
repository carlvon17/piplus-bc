"""Frozen vision-only Pi SVM evaluation in independent 1 kHz CPU MuJoCo."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from piplus_bc.onboard.evaluate import Native
from piplus_bc.onboard.sensors import Camera
from piplus_bc.robot.model import set_boxes

from .course import EDITION, REASONS, adjudicate, fixtures
from .geometry import Terrain, box_table, matrix
from .learning import VisualController
from .physics import Simulation, padded_boxes
from .reference import digest, write_json
from .sensors import Sensors


class CameraRig:
    """One MuJoCo renderer reused for each independent scene and robot."""

    def __init__(self, device):
        stub = SimpleNamespace(models=[None], data=[None])
        self.native = Native(stub)
        self.model = stub.models[0]
        self.device = device
        self.proc = Camera(device, 144, 108)
        self.last = None

    def close(self):
        self.native.renderer.close()

    def render(self, state, boxes):
        camera = self.native
        r = camera.renderer
        if self.last is not boxes:
            set_boxes(self.model, boxes)
            self.last = boxes
        camera.data.qpos[:] = state[:29]
        camera.data.qvel[:] = state[29:]
        mj.mj_forward(self.model, camera.data)
        r.update_scene(camera.data, camera="nav_camera", scene_option=camera.opts)
        r.disable_depth_rendering()
        color = r.render()
        r.enable_depth_rendering()
        return color, r.render()

    def measure(self, sim, x, ids, old):
        idx = np.flatnonzero(ids)
        rgb, depth = zip(*(self.render(sim.state[i], sim.boxes[i]) for i in idx))
        color = (
            torch.as_tensor(np.stack(rgb), device=self.device, dtype=torch.float32)
            / 255
        )
        d = torch.as_tensor(np.stack(depth), device=self.device, dtype=torch.float32)
        valid = x[idx]
        grid, lines = self.proc.project(
            color @ self.proc.luma, d, -matrix(valid[:, 3:7])[:, 2], valid[:, 27:29]
        )
        z = old.new_zeros((len(x), 2, 4))
        z[idx] = lines
        old[idx] = grid
        return old, z


def summarize(records):
    pairs = {}
    by = {}
    for r in records:
        ok = int(r["result"] == "success")
        if r["pair"] is not None:
            pairs.setdefault(r["pair"], []).append(ok)
        key = r["pattern"] or "flat"
        by[key] = by.get(key, 0) + ok
    return {
        "success": sum(by.values()),
        "n": len(records),
        "pairs": sum(len(t) == 2 and all(t) for t in pairs.values()),
        "worst": min(by.values()),
        "by_pattern": by,
        "reasons": dict(Counter(r["result"] for r in records)),
        "mean_m": float(np.mean([r["forward_m"] for r in records])),
        "mean_goal_m": float(np.mean([r["goal_m"] for r in records])),
    }


def section(sim, i, scene, t):
    m, d = sim.models[i], sim.data[i]
    box = sim.ids[5]

    def gap(bodies):
        return min(
            mj.mj_geomDistance(m, d, g, box, 2.0, None)
            for g, b in enumerate(m.geom_bodyid)
            if b in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])
        )

    return {
        "step": t,
        "offset_m": float(sim.state[i, 1] - scene.start_xyyaw[1]),
        "foot_xy_m": d.xpos[sim.ids[:2], :2].tolist(),
        "upper_arm_m": gap([m.body(s + "_upper_arm_link").id for s in ("r", "l")]),
        "forearm_m": gap(
            [
                m.body(s + part).id
                for s in ("r", "l")
                for part in ("_elbow_link", "_wrist_link")
            ]
        ),
    }


@torch.inference_mode()
def trials(
    net,
    scenes,
    device="cpu",
    native=False,
    trace=None,
    audit=False,
    lag=0,
    *,
    sim_factory=Simulation,
):
    n = len(scenes)
    sim = sim_factory(n, dt=0.001)
    for i, scene in enumerate(scenes):
        sim.reset(i, scene.boxes, start=scene.start_xyyaw)
    terrain = Terrain(device, box_table([s.boxes for s in scenes]))
    sensors = Sensors(n, device, terrain, net.motors.rest, noise=False, lag=lag)
    ids = torch.arange(n, device=device)
    command = torch.as_tensor(
        np.array([s.command for s in scenes]), device=device, dtype=torch.float32
    )
    sensors.reset(ids, command, lag=lag)
    prev = torch.zeros(n, 22, device=device)
    boxes = torch.tensor(
        np.stack([padded_boxes(s.boxes) for s in scenes]),
        device=device,
        dtype=torch.float32,
    )
    far = np.array([s.far for s in scenes])
    goal = np.array([s.goal_xyyaw for s in scenes])
    budget = np.array([s.budget_steps for s in scenes])
    near = np.array(
        [s.boxes[-1][0] + s.boxes[-1][2] if s.boxes else -np.inf for s in scenes]
    )
    active = np.ones(n, dtype=bool)
    held = np.zeros(n, dtype=int)
    best = np.full(n, np.inf)
    minimum = np.full(n, np.inf)
    support = np.full(n, np.inf)
    line_count = torch.zeros(n, device=device)
    records = [
        {"id": s.id, "pattern": s.pattern, "pair": s.pair, "sections": {}}
        for s in scenes
    ]
    if trace:
        states = [sim.state.copy()]
        actions = []
        metrics = []
    rig = CameraRig(device) if native else None
    pending = {}
    try:
        for t in range(1, int(budget.max()) + 1):
            x = torch.as_tensor(sim.state, dtype=torch.float32, device=device)
            if rig is not None:
                if t % 2 == 1:
                    pending[t + lag] = rig.measure(sim, x, active, sensors.grid.clone())
                sensors.read(
                    -matrix(x[:, 3:7])[:, 2],
                    x[:, 32:35],
                    x[:, 7:29],
                    x[:, 35:],
                    prev,
                    measurement=pending.pop(t, None),
                )
            else:
                sensors.update(x, prev, boxes, sparse=True)
            line_count += sensors.lines[:, :, 3].any(1)
            action = net(sensors.history, sensors.grid, sensors.lines, sensors.goal)
            prev = action - net.motors.rest
            u = action.cpu().numpy()
            if not active.all():
                u[~active] = net.motors.rest.cpu().numpy()
            state, stats = sim.step(u, audit=audit)
            if trace:
                states.append(state.copy())
                actions.append(u.copy())
                metrics.append(stats.copy())
            code, held = adjudicate(state, stats, goal, far, t, held, budget)
            distance = np.linalg.norm(state[:, :2] - goal[:, :2], axis=1)
            best = np.minimum(best, distance)
            minimum = np.minimum(minimum, stats[:, 6])
            support = np.minimum(support, stats[:, 0])
            for cm in (40, 25, 0):
                for i in np.flatnonzero(active & (state[:, 0] <= near + cm * 0.01)):
                    key = str(cm)
                    if key not in records[i]["sections"]:
                        records[i]["sections"][key] = section(sim, i, scenes[i], t)
            for i in np.flatnonzero(active & (code != 0)):
                rec = records[i]
                rec.update(
                    result=REASONS[code[i]],
                    steps=t,
                    hold=int(held[i]),
                    goal_m=float(distance[i]),
                    min_goal_m=float(best[i]),
                    forward_m=float(scenes[i].start_xyyaw[0] - state[i, 0]),
                    end_y=float(state[i, 1]),
                    line_frames=int(line_count[i]),
                    support_margin_m=float(support[i]),
                )
                if audit and scenes[i].boxes:
                    rec["clearance_m"] = float(minimum[i])
                if code[i] == 2:
                    rec.update(
                        body=sim.models[i].body(int(stats[i, 2])).name,
                        box=int(stats[i, 3]),
                        hit_substep=int(stats[i, 1]),
                    )
                active[i] = False
            if not active.any():
                break
    finally:
        if rig is not None:
            rig.close()
    if trace:
        np.savez_compressed(
            trace,
            state=np.stack(states),
            target=np.stack(actions),
            stats=np.stack(metrics),
            scene=np.array([json.dumps(s.as_dict()) for s in scenes]),
            steps=[r["steps"] for r in records],
        )
    return records


def evaluate(
    net, split, device="cpu", native=False, limit=None, trace=None, audit=False, lag=0
):
    tic = time.monotonic()
    scenes = fixtures(split)[:limit]
    rec = trials(net, scenes, device, native, trace, audit, lag)
    return {
        "split": split,
        "native": native,
        "device": device,
        "lag": lag,
        "dt": 0.001,
        "wall": round(time.monotonic() - tic, 2),
        **summarize(rec),
        "records": rec,
    }


STAGES = (
    ("flat", "mirror"),
    ("mirror", "double"),
    ("double", "dev"),
    ("mirror", "dev"),
)


def qualifies(stage, scores):
    a, b = (scores[k] for k in STAGES[stage])
    if stage == 0:
        return a["success"] >= 29 and b["pairs"] >= 16
    if stage == 1:
        return a["pairs"] >= 26 and b["success"] >= 32
    if stage == 2:
        return a["success"] >= 52 and b["success"] >= 64
    return a["pairs"] >= 28 and b["success"] >= 116 and b["worst"] >= 13


def check_stage(actor, stage, device, run, step):
    net = deepcopy(VisualController(actor)).eval()
    folder = run / f"dev_{step:06d}"
    folder.mkdir(exist_ok=True)
    scores = {}
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        for split in STAGES[stage]:
            record = evaluate(net, split, device)
            write_json(folder / f"{split}.json", record)
            scores[split] = {k: v for k, v in record.items() if k != "records"}
    finally:
        torch.set_float32_matmul_precision(previous)
    passed = qualifies(stage, scores)
    print(
        json.dumps(
            {"development": step, "stage": stage, "passed": passed, "scores": scores}
        ),
        flush=True,
    )
    write_json(
        folder / "summary.json",
        {"step": step, "stage": stage, "passed": passed, "scores": scores},
    )
    return passed


def main():
    from .checkpoint import actor_from

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--split",
        default="mirror",
        choices=["flat", "mirror", "double", "dev", "test", "original"]
        + (["guard"] if EDITION in ("v2", "v3", "v4") else []),
    )
    p.add_argument("--native", action="store_true")
    p.add_argument("--trace", type=Path)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--lag", type=int, default=0)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.split in ("test", "original") and (not a.native or a.limit or a.lag):
        p.error(
            "Formal trials use all cases with the native camera and nominal latency"
        )
    torch.set_num_threads(2)
    net, cfg, step = actor_from(a.actor, a.device)
    actor = VisualController(net).eval()
    seed = cfg.seed
    if a.trace:
        a.trace.parent.mkdir(parents=True, exist_ok=True)
    scores = evaluate(
        actor, a.split, a.device, a.native, a.limit, a.trace, a.audit, a.lag
    )
    scores.update(step=step, sha256=digest(a.actor), seed=seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, scores)
    print(json.dumps({k: v for k, v in scores.items() if k != "records"}))


if __name__ == "__main__":
    main()
