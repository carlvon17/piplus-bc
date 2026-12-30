"""Audit a complete BotLab lap from the package, independently of controller inputs.

Run python -m piplus_bc.deployment.verify_v2 from the project root to check the V2 ZIP.
The course coordinates below are for scoring only and are never sent to a policy.
"""

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mujoco as mj
import numpy as np
import yaml
from botlab import open_headless

from ..paths import V2_PROJECT


def border(x, y, radius):
    """Signed distance inside one line centre, including both arc/straight joins.

    Mirrors src/piplus_bc/pd.cc border(). Fold along the x axis. The straight ends
    where y = radius intersects the circle centred at (5, 0) of radius r+1.
    """
    span = np.sqrt(2 * radius + 1)
    right = np.hypot(x - 5, y)
    straight = np.hypot(np.maximum(x - 5 + span, 0), y - radius)
    on_arc = radius * (x - 5) + span * y >= 0
    dist = np.where(on_arc, np.minimum(straight, np.abs(right - radius - 1)), straight)
    inside = ((x <= 5) & (y <= radius)) | (right <= radius + 1)
    return np.where(x < 0, radius - np.hypot(x, y), np.where(inside, dist, -dist))


def overlap(poses, radii, lengths, intervals=16):
    # Orthogonal projection of a capsule is a 2D segment swept by a circle.
    # Test ALL capsules on BOTH soles. One sole touching the line is legal.
    along = lengths[:, None] * np.linspace(-1, 1, intervals + 1)
    x = poses[:, :, 0, None] + poses[:, :, 2, None] * along
    y = np.abs(poses[:, :, 1, None] + poses[:, :, 3, None] * along)
    d = np.minimum(border(x, y, 1.5), -border(x, y, 1.0))
    margin = (d.max(axis=2) + radii).max(axis=1)
    # Signed distance is 1-Lipschitz. Refine any apparent double exit whose
    # classification could depend on samples at the curved junctions.
    ambiguous = (margin < 0) & (margin >= -lengths.max() / intervals)
    if ambiguous.any() and intervals < 8192:
        margin[ambiguous] = overlap(poses[ambiguous], radii, lengths, intervals * 8)
    return margin


class Audit:
    """Recompute positions in private MjData after each actual 1 ms substep."""

    def __init__(self, physics):
        m = self.model = physics.model
        self.live = physics.data
        self.d = mj.MjData(m)
        self.dt = float(m.opt.timestep)
        if abs(self.dt - 0.001) > 1e-10:
            raise ValueError("Expected 1 kHz physics")
        self.root = m.body("base_link").id
        feet = [m.body(s + "_ankle_roll_link").id for s in ("r", "l")]
        self.soles = np.flatnonzero(
            np.isin(m.geom_bodyid, feet) & (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
        )
        assert len(self.soles) == 8
        self.radii, self.lengths = m.geom_size[self.soles, :2].T.copy()
        self.boxes = np.array(
            [m.geom(f"hb_obstacle_geom_{i:02d}").id for i in (1, 2, 3)]
        )
        self.robot = np.flatnonzero(
            (m.geom_bodyid > 0)
            & (m.geom_bodyid < m.body("hb_field").id)
            & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        )
        self.is_box = np.isin(np.arange(m.ngeom), self.boxes)
        self.bounds = m.geom_rbound[self.robot] + m.geom_rbound[self.boxes, None]
        self.poses = np.empty((512, len(self.soles), 4))
        self.n = self.filled = 0
        self.gap = self.margin = self.rzz = np.inf
        self.contact = self.outside = self.fall = None

    def sample(self, _frame):
        m, d = self.model, self.d
        self.n += 1
        if abs(self.live.time - self.n * self.dt) > 1e-6:
            raise RuntimeError("Non-contiguous physics timeline")
        d.qpos[:] = self.live.qpos
        mj.mj_fwdPosition(m, d)
        self.rzz = min(self.rzz, d.xmat[self.root, 8])
        if self.fall is None and (self.rzz < 0.70 or d.qpos[2] < 0.23):
            self.fall = self.n
        if self.contact is None and d.ncon and self.is_box[d.contact.geom].any():
            self.contact = self.n

        # Cull by enclosing spheres, measure the actual collision geometries.
        xyz = d.geom_xpos
        delta = xyz[self.boxes, None] - xyz[self.robot]
        bound = self.bounds + max(self.gap, 0.0)
        possible = np.einsum("ijk,ijk->ij", delta, delta) <= bound * bound
        if possible.any():
            for i, j in zip(*np.nonzero(possible)):
                distance = mj.mj_geomDistance(
                    m,
                    d,
                    self.boxes[i],
                    self.robot[j],
                    min(100.0, max(1e-6, self.gap)),
                    None,
                )
                if distance < self.gap:
                    self.gap = distance
                    self.closest = self.n

        self.poses[self.filled, :, :2] = xyz[self.soles, :2]
        self.poses[self.filled, :, 2:] = d.geom_xmat[self.soles, 2:6:3]
        self.filled += 1
        if self.filled == len(self.poses):
            self.flush()

    def flush(self):
        if not self.filled:
            return
        margins = overlap(self.poses[: self.filled], self.radii, self.lengths)
        offset = self.n - self.filled + 1
        if margins.min() < self.margin:
            self.margin = margins.min()
            self.tightest = offset + int(margins.argmin())
        exits = np.flatnonzero(margins < -1e-5)
        if self.outside is None and len(exits):
            self.outside = offset + int(exits[0])
        self.filled = 0

    def metrics(self):
        self.flush()

        def seconds(index):
            return None if index is None else round(index * self.dt, 3)

        return {
            "physics_steps": self.n,
            "first_box_contact_s": seconds(self.contact),
            "first_both_feet_out_s": seconds(self.outside),
            "first_fall_s": seconds(self.fall),
            "min_box_gap_m": round(float(self.gap), 6),
            "min_box_gap_s": seconds(self.closest),
            "min_support_margin_m": round(float(self.margin), 6),
            "min_support_margin_s": seconds(self.tightest),
            "max_tilt_deg": round(
                float(np.degrees(np.arccos(np.clip(self.rzz, -1, 1)))), 3
            ),
        }


def verify(root, steps=None, empty=False):
    budget = yaml.safe_load((root / "config/runtime.yaml").read_text())["steps"]
    with open_headless(root) as run:
        run.reset()
        d = run.physics.data
        start = d.qpos[:2].copy()
        audit = Audit(run.physics)
        recording = True
        run.session.registerSubstepObserver(
            lambda frame: audit.sample(frame) if recording else None
        )
        modes, gates = [], []
        closest = closest_time = None
        for t in range(min(steps or budget, budget)):
            xy = d.qpos[:2].round(4).tolist()
            run.step()
            if t == 0:
                first = d.qpos.copy()
            metrics = run.last_output.metrics
            mode = int(metrics["mode"])
            if not modes or mode != modes[-1]["mode"]:
                modes.append(
                    {
                        "mode": mode,
                        "t_s": t / 50,
                        "xy_m": xy,
                        "visible": bool(metrics["visible"]),
                        "clear_s": round(metrics["clear"], 3),
                    }
                )
            x, y = d.qpos[:2]
            # Ordered gates prevent a stationary robot near the start passing.
            checks = (
                x > 5 and y < -1.75,
                x > 6.8 and y > 0,
                x < 5 and y > 1.75,
                x < 0.5 and y > 0.9,
                x < -0.9 and y < 0,
            )
            if len(gates) < len(checks) and checks[len(gates)]:
                gates.append((t + 1) / 50)
            if len(gates) == len(checks):
                error = float(np.linalg.norm(d.qpos[:2] - start))
                if closest is None or error < closest:
                    closest, closest_time = error, (t + 1) / 50
            if run.completed:
                break
        assert audit.n == (t + 1) * 20
        score = audit.metrics()
        lap = closest is not None and closest <= 0.15
        sequence = [m["mode"] for m in modes]
        resumed = 2 in sequence and 0 in sequence[sequence.index(2) + 1 :]
        result = dict(
            mujoco=mj.__version__,
            completed=bool(run.completed),
            steps=t + 1,
            duration_s=round(float(d.time), 3),
            start_xy_m=start.round(5).tolist(),
            end_xy_m=d.qpos[:2].round(5).tolist(),
            end_distance_m=round(float(np.linalg.norm(d.qpos[:2] - start)), 5),
            closest_return_m=None if closest is None else round(closest, 5),
            closest_return_s=closest_time,
            gate_times_s=gates,
            lap_within_15cm=lap,
            resumed_tracking=resumed,
            expected_mode_sequence=([0] if empty else [0, 1, 2, 3, 0]),
            clean_lap=bool(
                run.completed
                and lap
                and (sequence == ([0] if empty else [0, 1, 2, 3, 0]))
                and audit.contact is audit.outside is audit.fall is None
            ),
            transitions=modes,
            **score,
        )
        recording = False
        run.reset()
        run.step()
        result["identical_first_step_after_reset"] = np.array_equal(
            first, run.physics.data.qpos
        )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project",
        type=Path,
        nargs="?",
        default=V2_PROJECT.with_suffix(".botlab.zip"),
    )
    parser.add_argument(
        "--start",
        choices=("01", "02", "03"),
        help="Override the initial XY in a temporary copy using the named track site",
    )
    parser.add_argument(
        "--empty",
        action="store_true",
        help="Move the three boxes away in a temporary copy and require continuous AMP tracking",
    )
    parser.add_argument("--steps", type=int, help="Cap the run for debugging")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    source = args.project.resolve()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        if source.is_dir():
            shutil.copytree(source, root, dirs_exist_ok=True)
        else:
            with ZipFile(source) as archive:
                if archive.testzip() is not None:
                    raise RuntimeError("Corrupt BotLab ZIP")
                archive.extractall(root)
        if args.start:
            scene = ET.parse(root / "assets/robot/scene.xml")
            site = scene.find(f".//site[@name='hb_start_{args.start}']")
            xy = [float(v) for v in site.attrib["pos"].split()[:2]]
            path = root / "config/robot.preset.yaml"
            preset = yaml.safe_load(path.read_text())
            preset["initialQpos"][:2] = xy
            path.write_text(yaml.safe_dump(preset, sort_keys=False, allow_unicode=True))
        if args.empty:
            xml_path = root / "assets/robot/scene.xml"
            scene = ET.parse(xml_path)
            for i in (1, 2, 3):
                body = scene.find(f".//body[@name='hb_obstacle_{i:02d}']")
                body.set("pos", f"{i} 8 0.2")
            scene.write(xml_path, encoding="unicode")
        result = verify(root, args.steps, args.empty)
        if args.empty:
            result["scene_override"] = "boxes moved off the track to y=8 m"
        if args.start:
            result["start_site_override"] = args.start
    if not source.is_dir():
        result["archive_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
    if args.steps is None and not (
        result["clean_lap"] and result["identical_first_step_after_reset"]
    ):
        raise SystemExit("Lap or reset check failed")


if __name__ == "__main__":
    main()
