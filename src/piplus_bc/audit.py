"""Measure supervised actors on held-out V4 layouts without teacher actions."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import torch

from .checkpoint import actor_from
from .course import EDITION, Scene
from .evaluate import summarize, trials
from .learning import VisualController
from .reference import DATA, digest, write_json


def evaluate_validation(actor_path: Path, out: Path, *, native=True):
    if EDITION != "v4":
        raise ValueError("Expected the V4 course for the supervised actors")
    records = json.loads((DATA / "manifest.json").read_text())["clips"]
    scenes = [Scene(**r["scene"]) for r in records if r["split"] == "validation"]
    actor, cfg, step = actor_from(actor_path, "cpu")
    policy = VisualController(actor).eval()
    rows = trials(policy, scenes, native=native, audit=True)
    for s, row in zip(scenes, rows, strict=True):
        row["nbox"] = len(s.boxes)
        row["both_margins_10cm"] = (
            row["support_margin_m"] >= 0.1
            and row.get("clearance_m", float("inf")) >= 0.1
        )
    by_count = {}
    for n in range(4):
        group = [r for r in rows if r["nbox"] == n]
        by_count[n] = {
            **summarize(group),
            "success_10cm": sum(
                r["result"] == "success" and r["both_margins_10cm"] for r in group
            ),
        }
    summary = {
        **summarize(rows),
        "success_10cm": sum(item["success_10cm"] for item in by_count.values()),
    }
    out.parent.mkdir(exist_ok=True, parents=True)
    write_json(
        out,
        {
            "split": "validation",
            "seed": cfg.seed,
            "step": step,
            "actor_sha256": digest(actor_path),
            "dataset": digest(DATA / "manifest.json"),
            "native": native,
            "dt": 0.001,
            "mujoco": mj.__version__,
            "summary": summary,
            "by_count": by_count,
            "records": rows,
        },
    )
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--proxy", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate_validation(args.actor, args.out, native=not args.proxy)
