"""Create and re-simulate new Pi reference motions. Never import a saved policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from piplus_bc.robot.model import (
    EFFORT,
    JOINT_NAMES,
    KD,
    KP,
    LIMITS,
    Q0,
    SCENE,
)

from .balance import controller, feedback, local_state
from .course import EDITION, HOLD, Scene, check_trace
from .gait import SOLE, plan
from .paths import MOTIONS as DATA
from .physics import Simulation


def digest(src):
    return hashlib.sha256(Path(src).read_bytes()).hexdigest()


def model_id():
    h = hashlib.sha256(SCENE.read_bytes())
    for v in (KP, KD, EFFORT, Q0, LIMITS):
        h.update(v.tobytes())
    return h.hexdigest()


def write_json(dst, obj):
    path = Path(dst)
    tmp = path.with_suffix(".partial")
    tmp.write_text(
        json.dumps(obj, allow_nan=False, indent=2, ensure_ascii=False) + "\n"
    )
    os.replace(tmp, path)


def execute(
    sim, scene, gait, commands=None, audit=True, return_plan=False, *, authored=None
):
    """Use full-state control offline, or replay the exact saved position targets.

    Only the target vector is passed to the simulator. No intervention in the
    root or generalized state after reset. A new target takes effect at t_k.
    """
    sim.reset(0, scene.boxes, start=scene.start_xyyaw)
    m, d = sim.models[0], sim.data[0]
    if commands is None:
        p = (
            plan(m, *scene.command[:2], scene.local_boxes, gait)
            if authored is None
            else authored
        )
        gains = feedback(m, p)
        n = len(p.pose) - 1
    else:
        n = len(commands)
    origin = np.array(scene.start_xyyaw[:2])
    states = np.empty((n + 1, 57))
    states[0] = sim.state[0]
    metrics = np.empty((n, 24))
    targets = np.empty((n, 22))
    feet = np.empty((n + 1, 2, 3))
    for k in range(n + 1):
        feet[k] = d.xpos[sim.ids[:2]] - d.xmat[sim.ids[:2]].reshape(2, 3, 3) @ np.array(
            [SOLE, 0, 0.05]
        )
        if k == n:
            break
        if commands is None:
            x, v = local_state(d.qpos, d.qvel, origin)
            # The factory preset starts 24.5 mm above the carpet. Let the robot
            # settle under gravity before using linearized stance feedback.
            targets[k] = controller(m, p, gains, k, x, v) if k >= 6 else p.target[0]
        else:
            targets[k] = commands[k]
        sim.step(targets[k], audit=audit)
        states[k + 1] = sim.state[0]
        metrics[k] = sim.stats[0]
    if return_plan:
        return states, targets, metrics, feet, p, gains
    return states, targets, metrics, feet


def assess(m, scene, states, targets, metrics, feet):
    result = check_trace(scene, states, metrics)
    clearance = int(np.argmin(metrics[:, 6]))
    contact = metrics[:, 14:16] > 40.0
    moving = np.linalg.norm(np.diff(feet[1:, :, :2], axis=0), axis=2) * 50.0
    planted = moving[contact[:-1] & contact[1:]]
    stable = (np.linalg.norm(states[:, 29:32], axis=1) <= 0.12) & (
        np.linalg.norm(states[:, 32:35], axis=1) <= 0.65
    )
    settled = np.flatnonzero(~stable[8:])
    first_hit = np.flatnonzero(metrics[:, 1] >= 0)
    first_self = np.flatnonzero(metrics[:, 4] >= 0)
    report = dict(
        **result,
        frames=len(states),
        duration_s=round(len(metrics) / 50, 3),
        stable_start_after_landing=int(settled[0]) if settled.size else len(states) - 8,
        min_box_clearance_m=float(metrics[clearance, 6]) if scene.boxes else None,
        closest_body=m.body(int(metrics[clearance, 7])).name if scene.boxes else None,
        closest_time_s=round((20 * clearance + metrics[clearance, 8]) / 1000.0, 3)
        if scene.boxes
        else None,
        first_hit=None if not first_hit.size else int(first_hit[0] + 1),
        self_contact=None
        if not first_self.size
        else [m.body(int(j)).name for j in metrics[first_self[0], 4:6]],
        min_support_m=float(metrics[:, 0].min()),
        peak_effort_fraction=float(metrics[:, 17].max()),
        torque_clipped_samples=int(metrics[:, 18].sum()),
        work_j=float(metrics[:, 19].sum()),
        joint_violation_rad=float(metrics[:, 20].max()),
        max_joint_speed=float(metrics[:, 21].max()),
        loaded_foot_speed_p95=float(np.percentile(planted, 95))
        if planted.size
        else None,
        upright_min=float(metrics[:, 22].min()),
        max_target_step_rad=float(abs(np.diff(targets, axis=0)).max()),
    )
    rules = {
        "goal": report["result"] == "success" and report["steps"] <= scene.budget_steps,
        "time": len(metrics) <= scene.budget_steps,
        "hold": report["hold_end"] >= HOLD
        and report["stable_start_after_landing"] >= HOLD,
        "finite": all(np.isfinite(v).all() for v in [states, targets, metrics, feet]),
        "upright": report["upright_min"] >= 0.90,
        "joints": report["joint_violation_rad"] < 1e-7,
        "target": np.all(targets >= LIMITS[:, 0]) and np.all(targets <= LIMITS[:, 1]),
        "contact": not first_hit.size and not first_self.size,
        "support": report["min_support_m"] >= (0.10 if EDITION == "v4" else 0.005),
        "clearance": not scene.boxes
        or report["min_box_clearance_m"] >= (0.10 if EDITION == "v4" else 0.010),
        "slip": bool(planted.size) and report["loaded_foot_speed_p95"] < 0.075,
    }
    report["failures"] = [k for k, v in rules.items() if not v]
    return report


def arrays(scene, states, targets, metrics, feet):
    q = states[:, 3:7].copy()
    q[1:] *= np.cumprod(
        np.where((q[:-1] * q[1:]).sum(1, keepdims=True) < 0, -1, 1), axis=0
    )
    omega = Rotation.from_quat(q, scalar_first=True).apply(states[:, 32:35])
    terrain = np.array(
        [
            [x, y, h * 0.5, 1.0, 0.0, 0.0, 0.0, 2 * w, 2 * w, h]
            for x, y, w, h, *_ in scene.boxes
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 10)
    return {
        "fps": np.array(50.0, dtype=np.float64),
        "joint_names": np.array(JOINT_NAMES),
        "root_pos_w": states[:, :3].astype("f"),
        "root_quat_w": q.astype("f"),
        "root_lin_vel_w": states[:, 29:32].astype("f"),
        "root_ang_vel_w": omega.astype("f"),
        "joint_pos": states[:, 7:29].astype("f"),
        "joint_vel": states[:, 35:].astype("f"),
        "terrain_boxes": terrain,
        "goal_xyyaw": np.array(scene.goal_xyyaw),
        "feet_w": feet.astype("f"),
        "support_force": np.vstack([np.zeros(2), metrics[:, 14:16]]).astype("f"),
        "target_rad": targets,
        "scene_json": np.array(json.dumps(scene.as_dict(), ensure_ascii=False)),
    }


def replay(sim, path):
    """Round trip from disk with only the original start and recorded PD targets."""
    with np.load(path, allow_pickle=False) as src:
        scene = Scene(**json.loads(str(src["scene_json"])))
        data = execute(sim, scene, None, src["target_rad"])
        got = arrays(scene, *data)
        if tuple(src["joint_names"]) != JOINT_NAMES:
            raise ValueError("Unexpected joint order")
        delta = max(
            float(np.abs(src[k] - got[k]).max(initial=0.0))
            for k in (
                "root_pos_w",
                "root_quat_w",
                "root_lin_vel_w",
                "root_ang_vel_w",
                "joint_pos",
                "joint_vel",
            )
        )
    report = assess(sim.models[0], scene, *data)
    if delta > 1e-5 or report["failures"]:
        raise ValueError(f"Bad replay of {path} ({delta}) {report}")
    return delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        manifest = json.loads((args.out / "manifest.json").read_text())
        if manifest["model"] != model_id():
            raise ValueError("Model assets changed")
        sim = Simulation(full=True)
        for clip in manifest["clips"]:
            path = args.out / clip["path"]
            if digest(path) != clip["sha256"]:
                raise ValueError(f"Clip changed: {path}")
            replay(sim, path)
        print(
            "Validated all", len(manifest["clips"]), "saved controls and motion fields"
        )
    else:
        parser.error(
            "Pass --verify to replay the bank. Use piplus_bc.authoring.generate to build it."
        )
