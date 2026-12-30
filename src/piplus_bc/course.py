"""Task definitions shared by offline authoring, training and frozen trials."""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from .paths import FIXTURES

EDITION = "v4"
FINISH = {1: 1.50, 2: 0.84, 3: 0.165}
BUDGET = {1: 500, 2: 800, 3: 1150}
REASONS = ("running", "success", "hit", "outside", "fall", "timeout")
HOLD = 25


@dataclass
class Scene:
    id: str
    boxes: list
    start_xyyaw: list
    goal_xyyaw: list
    budget_steps: int
    pattern: str = ""
    pair: int | None = None
    size_group: str = "varied"

    def __post_init__(self):
        arr = np.asarray(self.boxes, dtype=float).reshape(-1, 7)
        if not (
            0 <= len(arr) <= 3
            and np.isfinite(arr).all()
            and (arr[:, 2:4] > 0).all()
            and np.all(np.diff(arr[:, 0]) > 0)
        ):
            raise ValueError("Invalid active box list")
        side = "".join("L" if y < 1.25 else "R" for y in arr[::-1, 1])
        if side != self.pattern:
            raise ValueError("Incorrect traversal order")
        if not (
            len(self.start_xyyaw) == len(self.goal_xyyaw) == 3
            and self.budget_steps >= HOLD
        ):
            raise ValueError("Invalid command")

    def as_dict(self):
        return asdict(self)

    def fingerprint(self, mirror=False):
        arr = np.asarray(self.boxes, dtype=float).reshape(-1, 7)[:, :4].copy()
        if mirror:
            arr[:, 1] = 2.5 - arr[:, 1]
        if len(arr):
            return tuple(arr.round(5).ravel())
        return tuple(np.round(self.start_xyyaw + self.goal_xyyaw, 5))

    @property
    def command(self):
        _x, _y, yaw = self.start_xyyaw
        dx, dy, a = np.subtract(self.goal_xyyaw, self.start_xyyaw)
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([dx * c + dy * s, dy * c - dx * s, a])

    @property
    def far(self):
        return self.boxes[0][0] - self.boxes[0][2] if self.boxes else np.inf

    @property
    def local_boxes(self):
        if self.start_xyyaw[2] != np.pi:
            raise ValueError("Reference authoring expects heading pi")
        return [
            (self.start_xyyaw[0] - x, self.start_xyyaw[1] - y, w, h)
            for x, y, w, h, *_ in self.boxes[::-1]
        ]


def fixtures(split):
    src = (FIXTURES / f"{split}.jsonl").read_bytes()
    digests = {
        name: key
        for key, name in (
            line.split()
            for line in (FIXTURES.parent / "fixtures.sha256").read_text().splitlines()
        )
    }
    if hashlib.sha256(src).hexdigest() != digests[f"cases/{split}.jsonl"]:
        raise ValueError(f"Fixture digest mismatch for {split}")
    return [Scene(**json.loads(r)) for r in src.splitlines()]


def adjudicate(state, stats, goal, far, elapsed, held, budget):
    """Check the course rules on a batch of states. Zero is ongoing."""
    outside = stats[..., 0] < 0 if EDITION == "v4" else stats[..., 0] <= 0
    safe = (stats[..., 1] < 0) & ~outside
    rzz = stats[..., 22]
    fallen = (state[..., 2] < 0.23) | (rzz < 0.70) | ~np.isfinite(state).all(-1)
    w, x, y, z = np.moveaxis(state[..., 3:7], -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    stable = (
        safe
        & ~fallen
        & (stats[..., 12] < far)
        & (np.linalg.norm(state[..., :2] - goal[..., :2], axis=-1) <= 0.10)
        & (np.cos(yaw - goal[..., 2]) >= np.cos(np.pi / 12))
        & (rzz >= 0.90)
        & (np.linalg.norm(state[..., 29:32], axis=-1) <= 0.12)
        & (np.linalg.norm(state[..., 32:35], axis=-1) <= 0.65)
    )
    held = np.where(stable, held + 1, 0)
    code = np.select(
        [
            stats[..., 1] >= 0,
            outside,
            fallen,
            held >= HOLD,
            elapsed >= budget,
        ],
        [2, 3, 4, 1, 5],
        default=0,
    )
    return code, held


def check_trace(scene, states, stats):
    goal = np.array(scene.goal_xyyaw)
    t = np.arange(1, len(states))
    reason, stable = adjudicate(
        states[1:], stats, goal, scene.far, t, 0, scene.budget_steps
    )
    hold = t - np.maximum.accumulate(np.where(stable, 0, t))
    reason = np.where(hold >= HOLD, 1, reason)
    i = np.flatnonzero(reason)
    first = int(i[0]) if len(i) else len(reason) - 1
    return {
        "result": REASONS[int(reason[first])],
        "steps": first + 1,
        "hold_end": int(hold[-1]),
        "end_distance_m": float(np.linalg.norm(states[-1, :2] - goal[:2])),
    }
