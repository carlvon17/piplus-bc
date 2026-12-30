"""Recompute the offline author's local linear feedback for sampled training states.

These gains are strictly training data. Neither the planner nor the phase or
absolute root pose is included in the exported controller.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from piplus_bc.onboard.model import Motors

from .balance import feedback
from .course import EDITION
from .gait import Gait, plan
from .motions import Bank
from .physics import Simulation
from .reference import DATA, digest

# V4 uses the full nominal pose because the three-component orientation
# placeholder in the original cache was always zero (identity base).
NOMINAL_SHAPES = {
    "pose": (29,),
    "vel": (28,),
    "target": (22,),
    "load": (2,),
    "acc": (28,),
    "wrenches": (2, 6),
}


def _read_nominal(path, n, boxed):
    with np.load(path, allow_pickle=False) as src:
        if not boxed and not any(k.startswith("nominal_") for k in src.files):
            # Unchanged no-box clips can still be authored by the V1 planner.
            return None
        arrays = {}
        for key, shape in NOMINAL_SHAPES.items():
            field = "nominal_" + key
            if field not in src:
                raise ValueError(f"{path} lacks {field}")
            arr = src[field]
            if (
                arr.shape != (n, *shape)
                or arr.dtype != np.float64
                or not np.isfinite(arr).all()
            ):
                raise ValueError(f"Invalid {field} in {path}")
            arrays[key] = arr
    norm = np.linalg.norm(arrays["pose"][:, 3:7], axis=1)
    if np.max(np.abs(norm - 1.0)) > 1e-6:
        raise ValueError(f"Invalid nominal quaternion in {path}")
    return SimpleNamespace(**arrays)


@lru_cache(maxsize=1)
def _model():
    return Simulation().models[0]


def _clip(job):
    scene, record, n, source = job
    model = _model()
    p = None
    if source is not None:
        p = _read_nominal(source / record["path"], n, bool(scene.boxes))
    if p is None:
        gait = Gait(**record["gait"])
        p = plan(model, *scene.command[:2], scene.local_boxes, gait)
        assert len(p.pose) == n
        assert np.allclose(p.pose[:, 3], 1.0)

    K = feedback(model, p)
    ff = (p.target + np.roll(p.target, -1, axis=0)) / 2
    ff[-1] = p.target[-1]
    ff[:6] = p.target[0]
    K[:6] = 0.0
    pose = p.pose if source is not None else np.delete(p.pose, 3, axis=1)
    return np.concatenate((pose, p.vel, ff, K.reshape(n, -1)), axis=1, dtype=np.float32)


def precompute(bank, path, workers=1):
    if workers < 1:
        raise ValueError("Expected a positive number of workers")
    started = time.monotonic()
    source = DATA if EDITION == "v4" else None
    width = (57 if source is not None else 56) + 22 + 22 * 56
    buffer = np.empty((len(bank.state), width), dtype=np.float32)
    jobs = [
        (scene, record, n, source)
        for scene, record, n in zip(
            bank.scenes, bank.records, bank.lengths, strict=True
        )
    ]
    pool = (
        ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
        if workers > 1
        else nullcontext()
    )
    with pool as executor:
        rows = map(_clip, jobs) if executor is None else executor.map(_clip, jobs)
        for i, row in enumerate(rows):
            offset = bank.offsets[i]
            buffer[offset : offset + bank.lengths[i]] = row
            if (i + 1) % 16 == 0:
                print(
                    f"{i + 1} / {len(bank)}  {time.monotonic() - started:.1f}s",
                    flush=True,
                )
    assert np.isfinite(buffer).all()
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(
            f,
            values=buffer,
            bank=digest(DATA / "manifest.json"),
            clips=np.array([s.id for s in bank.scenes]),
        )
    os.replace(tmp, path)


def local_coords(x, origin, nominal=None):
    """World to entrance frame, rotation in the nominal body's tangent space.

    For V1–3, nominal orientation is identity. For V4, match
    mj_differentiatePos(nominal, actual) including under disturbances.
    """
    w, a, b, c = x[:, 3:7].unbind(1)
    v = torch.stack((b, -a, -w), 1)
    if nominal is not None:
        # Relative quaternion conjugate(q_nominal) * q_local, scalar first.
        nw, nv = nominal[:, :1], nominal[:, 1:]
        v, c = (
            nw * v - c[:, None] * nv - torch.linalg.cross(nv, v),
            nw[:, 0] * c + (nv * v).sum(1),
        )
    v = torch.where(c[:, None] < 0, -v, v)
    magnitude = v.norm(dim=1, keepdim=True).clamp_min(1e-9)
    rot = v * (2 * torch.atan2(magnitude, c[:, None].abs()) / magnitude)
    return torch.cat(
        (origin - x[:, :2], x[:, 2:3], rot, x[:, 7:29], -x[:, 29:31], x[:, 31:]), 1
    )


class Feedback:
    def __init__(self, bank, path):
        self.bank = bank
        self.m = Motors().to(bank.device)
        with np.load(path, allow_pickle=False) as f:
            if str(f["bank"]) != digest(DATA / "manifest.json") or list(f["clips"]) != [
                s.id for s in bank.scenes
            ]:
                raise ValueError("Feedback table and bank differ")
            self.buffer = torch.from_numpy(f["values"]).to(bank.device)
        self.authored = EDITION == "v4"
        width = (57 if self.authored else 56) + 22 + 22 * 56
        if self.buffer.shape != (len(bank.state), width):
            raise ValueError("Feedback table has the wrong layout for this bank")
        self.origin = bank.state[bank.begin, :2]

    def target(self, ids, index, x):
        row = self.buffer[index]
        if self.authored:
            local = local_coords(x, self.origin[ids], row[:, 3:7])
            err = torch.cat(
                (local[:, :3] - row[:, :3], local[:, 3:6], local[:, 6:] - row[:, 7:57]),
                1,
            )
            offset = 57
        else:
            err = local_coords(x, self.origin[ids]) - row[:, :56]
            offset = 56
        target = row[:, offset : offset + 22] + (
            row[:, offset + 22 :].view(-1, 22, 56) @ err[:, :, None]
        ).squeeze(-1)
        return target.clamp(*self.m.limits.T)

    def verify(self):
        peak = 0.0
        for indices in torch.arange(
            len(self.bank.state), device=self.bank.device
        ).split(4096):
            ids = torch.searchsorted(self.bank.last, indices)
            mask = indices < self.bank.last[ids]
            a = self.target(ids, indices, self.bank.state[indices])
            peak = max(
                peak,
                float(
                    (a[mask] - self.m.rest - self.bank.action[indices[mask]])
                    .abs()
                    .max()
                ),
            )
        if peak > 3e-5:
            raise RuntimeError(
                f"Feedback law disagrees with saved control traces by {peak} rad"
            )
        return peak


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=4 if EDITION == "v4" else 1)
    opts = p.parse_args()
    torch.set_num_threads(2)
    bank = Bank("cpu")
    if not opts.verify:
        precompute(bank, opts.path, workers=opts.workers)
    print("Max replay discrepancy, radians:", Feedback(bank, opts.path).verify())
