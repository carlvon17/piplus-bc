"""Scene-aligned, immutable motion banks. The evaluation fixtures are never motions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from piplus_bc.robot.model import JOINT_NAMES, LIMITS, Q0

from .course import Scene
from .geometry import Terrain, box_table, matrix
from .physics import initial_state, padded_boxes
from .reference import DATA, digest, model_id


def load_motion(path, record):
    if digest(path) != record["sha256"] or record["audit"]["failures"]:
        raise ValueError(f"Bad or unaudited reference: {path}")
    with np.load(path, allow_pickle=False) as f:
        scene = Scene(**json.loads(str(f["scene_json"])))
        if (
            scene.as_dict() != record["scene"]
            or int(f["fps"]) != 50
            or tuple(f["joint_names"]) != JOINT_NAMES
        ):
            raise ValueError(f"Unexpected motion metadata: {path}")
        q = f["root_quat_w"]
        if (abs(np.linalg.norm(q, axis=1) - 1) > 0.00001).any() or (
            (q[:-1] * q[1:]).sum(1) < 0
        ).any():
            raise ValueError(f"Discontinuous quaternion in {path}")
        gyro = Rotation.from_quat(q, scalar_first=True).inv().apply(f["root_ang_vel_w"])
        states = np.column_stack(
            [
                f["root_pos_w"],
                q,
                f["joint_pos"],
                f["root_lin_vel_w"],
                gyro,
                f["joint_vel"],
            ]
        ).astype(np.float32)
        u = f["target_rad"]
        if (
            states.shape != (record["audit"]["frames"], 57)
            or u.shape != (len(states) - 1, 22)
            or not np.isfinite(states).all()
            or not np.isfinite(u).all()
            or np.any(u < LIMITS[:, 0])
            or np.any(u > LIMITS[:, 1])
        ):
            raise ValueError(f"Malformed motion: {path}")
        np.testing.assert_allclose(
            states[0], initial_state(scene.start_xyyaw), atol=2e-6
        )
        np.testing.assert_allclose(
            f["terrain_boxes"][:, 0],
            box_table([scene.boxes])[0, : len(scene.boxes)].numpy(),
        )
        # No transition at the last frame. The last command is held for padding.
        actions = (np.vstack([u, u[-1]]) - Q0).astype(np.float32)
    return scene, states, actions


def motion_goal(reference, aux):
    """SVM actor_goal_pos=True layout with 10x44 + 10x3 + 10x6 features."""
    content = torch.cat((reference[..., 7:29], reference[..., 35:]), -1)
    inv = matrix(aux[:, 3:7]).transpose(-1, -2)
    rel = (reference[..., :3] - aux[:, None, :3]) @ inv.transpose(-1, -2)
    ori = (inv[:, None] @ matrix(reference[..., 3:7]))[..., :2]
    return torch.cat([content.flatten(1), rel.flatten(1), ori.flatten(1)], 1)


class Bank:
    def __init__(
        self, device="cpu", split="train", data=DATA, max_boxes=3, first=False
    ):
        manifest = json.loads((Path(data) / "manifest.json").read_text())
        if manifest["model"] != model_id():
            raise ValueError("Robot and motions have different calibration")
        if split not in ("train", "validation"):
            raise ValueError("Only independent motion sets may be loaded")
        self.records = [
            r
            for r in manifest["clips"]
            if r["split"] == split
            and len(r["scene"]["boxes"]) <= max_boxes
            and (
                not first
                or (
                    r["route"] in ("S01", "S02", "B02", "B03")
                    and r["scene"]["id"].endswith("_00")
                )
            )
        ]
        if not self.records:
            raise ValueError("No valid motions")
        self.scenes = []
        self.device = device
        self.split = split
        states = []
        actions = []
        for record in self.records:
            scene, x, u = load_motion(Path(data) / record["path"], record)
            self.scenes.append(scene)
            states.append(x)
            actions.append(u)
        self.lengths = np.array([len(s) for s in states])
        self.offsets = np.cumsum(self.lengths) - self.lengths
        self.tensor = lambda x, dtype=torch.float32: torch.as_tensor(
            np.asarray(x), dtype=dtype, device=device
        )
        self.state = self.tensor(np.concatenate(states))
        self.action = self.tensor(np.concatenate(actions))
        self.begin = self.tensor(self.offsets, torch.long)
        self.last = self.tensor(self.offsets + self.lengths - 1, torch.long)
        self.counts = self.tensor([len(s.boxes) for s in self.scenes], torch.long)
        self.boxes = self.tensor([padded_boxes(s.boxes) for s in self.scenes])
        self.goal = self.tensor([s.goal_xyyaw for s in self.scenes])
        self.command = self.tensor([s.command for s in self.scenes])
        self.far = self.tensor([s.far if s.boxes else 10.0 for s in self.scenes])
        self.budget = self.tensor([s.budget_steps for s in self.scenes], torch.long)
        self.terrain = Terrain(device, box_table([s.boxes for s in self.scenes]))
        self.stride = torch.arange(10, device=device) * 5
        self._bodies = None
        counts = self.counts.cpu().numpy()
        self.weights = torch.zeros((4, len(self.scenes)), device=device)
        for k in range(4):
            if not (counts == k).any():
                continue
            patterns = {s.pattern for s in self.scenes if len(s.boxes) == k}
            for pat in patterns:
                mask = self.tensor([s.pattern == pat for s in self.scenes])
                self.weights[k] += mask / (mask.sum() * len(patterns))

    def __len__(self):
        return len(self.scenes)

    @torch.no_grad()
    def cache_bodies(self):
        if self._bodies is not None:
            return
        outputs = []
        for x in self.state.split(2048):
            f = self.terrain.frames(x[:, :7], x[:, 7:29])
            outputs.append(self.terrain.bodies(f, x))
        self._bodies = tuple(torch.cat(x, 0) for x in zip(*outputs))

    def bodies(self, idx):
        return tuple(arr[idx] for arr in self._bodies)

    def sample(self, n, mixture):
        weights = (
            torch.as_tensor(mixture, device=self.device, dtype=torch.float32)
            @ self.weights
        )
        return torch.multinomial(weights, n, replacement=True)

    def frame(self, ids, elapsed):
        return torch.minimum(self.begin[ids] + elapsed, self.last[ids])

    def motion(self, ids, elapsed, aux):
        idx = self.frame(ids, elapsed)
        future = torch.minimum(idx[:, None] + self.stride, self.last[ids][:, None])
        return motion_goal(self.state[future], aux)
