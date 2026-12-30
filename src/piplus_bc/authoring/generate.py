"""Generate complete V4 bank and independently replay motor targets at 1 kHz."""

import argparse
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

from ..course import EDITION, Scene
from ..gait import Gait, plan
from ..paths import AUTHORING, OUTPUTS
from ..physics import Simulation
from ..reference import arrays, assess, digest, execute, model_id, replay, write_json
from .motion import base, gen
from .vision import View

source = AUTHORING / "source_layouts.json"

WORK = OUTPUTS / "motion_builder"


@lru_cache(None)
def sim():
    if EDITION != "v4":
        raise RuntimeError("Expected a V4 motion bank")
    return Simulation()


def trial(m, r, opt):
    sc = Scene(**r["scene"])
    g = Gait(**r["gait"])
    if sc.boxes:
        g = replace(g, **{k: v for k, v in opt.items() if hasattr(g, k)})
        p, _ = gen(m.models[0], sc, g, opt)
    else:
        p = plan(m.models[0], *sc.command[:2], sc.local_boxes, g)
    data = execute(m, sc, g, authored=p)
    a = assess(m.models[0], sc, *data)
    return sc, g, p, data, a


def choices(r):
    sc = Scene(**r["scene"])
    n = len(sc.boxes)
    if not n:
        yield {}
        return
    gap = min(np.diff([b[0] for b in sc.local_boxes]), default=0.70)
    plateau = min(0.23, gap * 0.33, (sc.command[0] - sc.local_boxes[-1][0]) * 0.51)
    # Keep the same arm curve. Adapt the progress grid to the length of each layout.
    switches = sum(a != b for a, b in zip(sc.pattern, sc.pattern[1:]))

    steps = {1: 21, 2: 34, 3: 46}[n] - 2 * (n - 1 - switches)
    opt = {
        **base,
        "step": sc.command[0] / steps,
        "frames": 17,
        "exit_span": None,
        "d": 0.11,
        "plateau": plateau,
        "sway": 0.015,
        "pitch": 14,
        "tail": 1.96 if n < 3 else 2.12,
        "glance": [-15 if sc.pattern[-1] == "L" else 15, 35],
    }
    yield opt
    for extra, cl, wi, ht, pl, bend, yaw in [
        (2, 0.265, 0.099, 0.333, 0.20, 0.94, 7),
        (1, 0.262, 0.094, 0.334, 0.184, 0.89, 6),
        (1, 0.263, 0.101, 0.332, 0.207, 1.18, 9),
        (0, 0.262, 0.096, 0.332, 0.196, 0.75, 8),
    ]:
        yield {
            **opt,
            "step": sc.command[0] / (steps + extra),
            "width": wi,
            "clearance": cl,
            "height": ht,
            "plateau": min(pl, plateau),
            "bend": bend,
            "yaw": yaw,
        }
    # For a late exit turn, the inside ankle can clip the last corner.
    # Narrow the stance and delay the turn back towards the centre.
    for w, cl, pl, shift in [
        (0.097, 0.274, 0.203, 0.003),
        (0.098, 0.270, 0.204, 0.008),
        (0.10, 0.275, 0.211, 0.005),
        (0.095, 0.269, 0.195, 0.0),
        (0.105, 0.278, 0.212, 0.009),
        (0.099, 0.270, 0.20, 0.011),
    ]:
        for extra in (2, 3, 4, 6):
            yield {
                **opt,
                "step": sc.command[0] / (steps + extra),
                "width": w,
                "clearance": cl,
                "plateau": min(pl, plateau),
                "shift": shift,
                "yaw": 7,
                "bend": 0.92,
            }


def run(r):
    name = r["scene"]["id"]
    dest = WORK / r["split"]
    dest.mkdir(exist_ok=True, parents=True)
    record = dest / (name + ".json")
    if record.is_file() and (dest / (name + ".npz")).is_file():
        return
    m = sim()
    fails = []
    for opt in choices(r):
        sc, g, p, data, a = trial(m, r, opt)

        # The independent V4 support meter uses the better signed sole overlap.
        gap = a["min_box_clearance_m"] if sc.boxes else 1.0
        support = a["min_support_m"]
        if a["failures"] or a["torque_clipped_samples"] or min(gap, support) <= 0.1001:
            fails.append(
                [
                    a["failures"],
                    a["torque_clipped_samples"],
                    round(gap, 5),
                    round(support, 5),
                    a["closest_body"],
                    a["closest_time_s"],
                ]
            )
            continue
        path = dest / (name + ".npz")
        nominal = {
            "nominal_" + k: getattr(p, k)
            for k in ("pose", "vel", "target", "acc", "load", "wrenches")
        }
        np.savez_compressed(path, **arrays(sc, *data), **nominal)
        a["replay_max_abs"] = replay(sim(), path)
        x = {
            **r,
            "audit": a,
            "v4": opt,
            "gait": asdict(g),
            "sha256": digest(path),
            "v4_trial": len(fails),
        }
        write_json(record, x)
        (dest / (name + ".failed")).unlink(missing_ok=True)
        return [name, "ok", len(fails), round(gap, 4), round(support, 4)]
    write_json(dest / (name + ".failed"), fails)
    return [name, "fail", fails[0]]


def finalize(manifest):
    dst = OUTPUTS / "motions"
    if dst.exists():
        raise FileExistsError(f"Refusing to replace a sealed bank: {dst}")
    if manifest["model"] != model_id() or EDITION != "v4":
        raise ValueError("Need the V4 model and the original layouts")
    records = []
    seen = set()
    with tempfile.TemporaryDirectory(dir=OUTPUTS) as staging, ExitStack() as stack:
        temp = Path(staging)
        view = View(stack)
        for ref in manifest["clips"]:
            path = WORK / ref["path"]
            r = json.loads(path.with_suffix(".json").read_text())
            a = r["audit"]
            if (
                any(r[k] != ref[k] for k in ("scene", "split", "route", "path"))
                or r["path"] in seen
            ):
                raise ValueError(f"Unexpected layout {path}")
            seen.add(r["path"])
            if (
                digest(path) != r["sha256"]
                or a["failures"]
                or a["torque_clipped_samples"]
                or a["min_support_m"] <= 0.10
                or (r["scene"]["boxes"] and a["min_box_clearance_m"] <= 0.10)
            ):
                raise ValueError(f"Rejected motion {path}")
            if view.check((r["path"], path, r["sha256"]), 50, False, None)[
                "arm_frames"
            ]:
                raise ValueError(f"Arm occlusion in {path}")
            (temp / r["split"]).mkdir(exist_ok=True)
            shutil.copy2(path, temp / r["path"])
            records.append(r)
        write_json(
            temp / "manifest.json",
            {
                **manifest,
                "version": 4,
                "mujoco": mj.__version__,
                # The V4 checkpoint fingerprints the entire manifest, including this legacy ID.
                "source": "pi_svm.v4.generate",
                "layout_sha256": digest(source),
                "arm_sha256": digest(AUTHORING / base["arc"] / "arc.npz"),
                "clips": records,
                "rejections": sum(r["v4_trial"] for r in records),
            },
        )
        temp.rename(dst)
    print(f"Sealed {len(records)} motions in {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()
    manifest = json.loads(source.read_text())
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, manifest["clips"]):
            if result:
                print(result, flush=True)
    if args.finalize:
        finalize(manifest)
