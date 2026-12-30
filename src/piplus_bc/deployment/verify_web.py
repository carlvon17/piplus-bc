"""Score poses captured at each 50 Hz BotLab Web control step. No policy input."""

import json
import sys
from types import SimpleNamespace

from ..paths import V2_PROJECT

DATA = V2_PROJECT.parent / "validation"
SCENE = V2_PROJECT / "assets/robot/scene.xml"


def score(path):
    import mujoco as mj
    import numpy as np

    from .verify_v2 import Audit

    with np.load(path, allow_pickle=False) as capture:
        time, poses = capture["time"], capture["qpos"]
    assert len(time) == len(poses) > 0
    assert np.allclose(time, np.arange(1, len(poses) + 1) * 0.02, atol=1e-6, rtol=0.0)
    assert np.isfinite(poses).all()
    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    audit = Audit(SimpleNamespace(model=model, data=data))
    audit.dt = 0.02
    for t, q in zip(time, poses):
        data.time = t
        data.qpos[:] = q
        audit.sample(None)
    metrics = audit.metrics()
    metrics["sampled_poses"] = metrics.pop("physics_steps")
    metrics["sample_period_s"] = 0.02
    metrics["duration_s"] = round(float(time[-1]), 3)
    metrics["start"] = "bend exit" if "gray" in path.name else "01"
    metrics["box_color"] = "gray" if "gray" in path.name else "original"
    metrics["end_xy_m"] = poses[-1, :2].round(4).tolist()
    # The grey tests start late on the course. Only score a return for the full lap.
    if "gray" not in path.name:
        gates = []
        for t, (x, y) in zip(time, poses[:, :2]):
            checks = (
                x > 5 and y < -1.75,
                x > 6.8 and y > 0,
                x < 5 and y > 1.75,
                x < 0.5 and y > 0.9,
                x < -0.9 and y < 0,
            )
            if len(gates) < len(checks) and checks[len(gates)]:
                gates.append(float(t))
        metrics["ordered_gates_s"] = np.round(gates, 3).tolist()
        if len(gates) == 5:
            dist = np.linalg.norm(poses[:, :2] - [0.55, -1.25], axis=1)
            idx = np.argmin(np.where(time >= gates[-1], dist, np.inf))
            metrics.update(
                closest_return_s=round(float(time[idx]), 2),
                closest_return_m=round(float(dist[idx]), 5),
            )
    return metrics


if __name__ == "__main__":
    report = (DATA / "web.json").read_text(encoding="utf-8")
    expected = json.loads(report)
    captures = {name: DATA / f"{name}.npz" for name in expected}
    missing = [path.name for path in captures.values() if not path.is_file()]
    if len(missing) == len(captures):
        print(
            "Archived Web report only. Raw captures are absent, no scores recomputed.",
            file=sys.stderr,
        )
        sys.stdout.write(report)
        raise SystemExit(0)
    if missing:
        raise SystemExit("Incomplete Web captures. Missing " + ", ".join(missing))
    tests = {name: score(path) for name, path in captures.items()}
    print(json.dumps(tests, ensure_ascii=False, indent=2, allow_nan=False))
    if tests != expected:
        raise SystemExit("Recomputed Web scores differ from the frozen report")
