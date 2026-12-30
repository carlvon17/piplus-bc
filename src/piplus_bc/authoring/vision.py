"""Audit Pi reference arm visibility on the actual nav_camera visual meshes.

Run with PYTHONPATH=src python -m piplus_bc.authoring.vision [data dir or NPZ].
Frames proven arm-free by a separating plane need no rasterization. Pass
--full-render to check every sample against MuJoCo's segmentation buffer.
"""

import argparse
import csv
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from piplus_bc.physics import padded_boxes
from piplus_bc.robot.calibration import FOV
from piplus_bc.robot.model import JOINT_NAMES, robot_xml, set_boxes

from ..paths import MOTIONS, OUTPUTS

W, H = 144, 108
PARTS = ("shoulder_pitch", "shoulder_roll", "upper_arm", "elbow", "wrist")
NAMES = tuple(f"{side}_{part}_link" for side in ("r", "l") for part in PARTS)
PAD = 0.001


def files(root):
    if root.is_file():
        return [(root.name, root, None)]
    manifest = root / "manifest.json"
    if manifest.is_file():
        clips = json.loads(manifest.read_text())["clips"]
        return [(c["path"], root / c["path"], c["sha256"]) for c in clips]
    return [(str(p.relative_to(root)), p, None) for p in sorted(root.glob("*/*.npz"))]


class View:
    """One MuJoCo model and at most one GL context for an entire motion bank."""

    def __init__(self, stack):
        tree = ET.fromstring(robot_xml())
        camera = tree.find('.//camera[@name="nav_camera"]')
        for key in ("sensorsize", "focalpixel", "principalpixel"):
            camera.attrib.pop(key, None)
        camera.set("fovy", str(FOV))
        self.m = m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
        self.d = mj.MjData(m)
        self.stack = stack
        self.renderer = None
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0
        self.cam = m.camera("nav_camera").id
        if (
            m.cam_projection[self.cam] != 0
            or m.cam_distortion[self.cam].any()
            or m.cam_sensorsize[self.cam].any()
        ):
            raise ValueError("Expected the symmetric perspective nav_camera")
        h = np.tan(np.deg2rad(FOV / 2))
        w = h * W / H
        # Camera faces -z. Omit near/far clipping to enlarge the tested frustum.
        planes = np.array([[1, 0, w], [-1, 0, w], [0, 1, h], [0, -1, h], [0, 0, 1]])
        self.planes = planes / np.linalg.norm(planes, axis=1, keepdims=True)
        self.limb = np.zeros(m.ngeom + 1, dtype=np.uint8)
        for j, name in enumerate(NAMES, 1):
            visible = (m.geom_bodyid == m.body(name).id) & self.opt.geomgroup[
                m.geom_group
            ].astype(bool)
            if not visible.any() or np.any(
                m.geom_type[visible] != mj.mjtGeom.mjGEOM_MESH
            ):
                raise ValueError(f"Expected visual meshes on {name}")
            self.limb[np.flatnonzero(visible)] = j
        self.ids = np.flatnonzero(self.limb)
        self.verts = []
        for i in m.geom_dataid[self.ids]:
            a, n = m.mesh_vertadr[i], m.mesh_vertnum[i]
            self.verts.append(m.mesh_vert[a : a + n].astype(float))
        # Compute extents directly from all visual vertices, never contact geoms.
        lo = np.array([v.min(0) for v in self.verts])
        hi = np.array([v.max(0) for v in self.verts])
        self.center, self.radius = (hi + lo) / 2, (hi - lo) / 2

    def outside(self):
        """Require one frustum plane separating each complete arm mesh."""
        d = self.d
        normals = self.planes @ d.cam_xmat[self.cam].reshape(3, 3).T
        local = normals @ d.geom_xmat[self.ids].reshape(-1, 3, 3)
        dist = (d.geom_xpos[self.ids] - d.cam_xpos[self.cam]) @ normals.T
        # Exact per-plane minima on each transformed local bounding box.
        lower = dist + (
            local * self.center[:, None, :] - abs(local) * self.radius[:, None, :]
        ).sum(2)
        for j in np.flatnonzero(lower.max(1) <= PAD):
            # A linear functional on a mesh triangle attains its minimum at
            # a vertex. An ambiguous result always goes to the renderer.
            mins = (self.verts[j] @ local[j].T).min(0) + dist[j]
            if mins.max() <= PAD:
                return False
        return True

    def pixels(self):
        if self.renderer is None:
            self.renderer = self.stack.enter_context(
                mj.Renderer(self.m, height=H, width=W)
            )
            self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.d, camera="nav_camera", scene_option=self.opt)
        seg = self.renderer.render()
        geoms = np.where(seg[..., 1] == mj.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        body = self.limb[geoms]
        center = body[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4]
        return np.bincount(body.ravel(), minlength=len(NAMES) + 1)[
            1:
        ], np.count_nonzero(center)

    def check(self, entry, fps, full_render, csv_out):
        name, path, expect = entry
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expect and digest != expect:
            raise ValueError(f"Digest mismatch for {path}")
        with np.load(path, allow_pickle=False) as z:
            if z["fps"].item() != 50 or tuple(z["joint_names"]) != JOINT_NAMES:
                raise ValueError(f"Expected a 50 Hz Pi reference in {path}")
            scene = json.loads(str(z["scene_json"]))
            q = np.column_stack(
                [z[k] for k in ("root_pos_w", "root_quat_w", "joint_pos")]
            )[:: 50 // fps]
        if not len(q) or q.shape[1] != self.m.nq or not np.isfinite(q).all():
            raise ValueError(f"Invalid reference poses in {path}")
        set_boxes(self.m, padded_boxes(scene["boxes"]))
        counts = np.zeros((len(q), len(NAMES)), int)
        center = np.zeros(len(q), int)
        rendered = 0
        for k, pose in enumerate(q):
            self.d.qpos[:] = pose
            mj.mj_fwdKinematics(self.m, self.d)
            if full_render or not self.outside():
                counts[k], center[k] = self.pixels()
                rendered += 1
        arms = counts.sum(1)
        worst = int(arms.argmax())
        if csv_out is not None:
            csv_out.writerows(
                (name, k / fps, a, c, *cnt)
                for k, (a, c, cnt) in enumerate(zip(arms, center, counts))
            )
        return {
            "path": name,
            "sha256": digest,
            "boxes": len(scene["boxes"]),
            "frames": len(q),
            "rendered_frames": rendered,
            "arm_frames": int(np.count_nonzero(arms)),
            "center_frames": int(np.count_nonzero(center)),
            "center_fully_covered_frames": int(np.sum(center == W * H // 4)),
            "arm_over_half_frames": int(np.sum(arms > W * H // 2)),
            "arm_pixels": int(arms.sum()),
            "center_pixels": int(center.sum()),
            "max_arm_pixels": int(arms.max()),
            "max_center_pixels": int(center.max()),
            "arm_max_pct": round(float(100 * arms.max() / (W * H)), 4),
            "center_max_pct": round(float(100 * center.max() / (W * H // 4)), 4),
            "worst_limb": NAMES[counts[worst].argmax()] if arms[worst] else None,
            "arm_worst_s": worst / fps if arms[worst] else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=MOTIONS)
    parser.add_argument("--out", type=Path, default=OUTPUTS / "vision.json")
    parser.add_argument("--fps", type=int, choices=(25, 50), default=25)
    parser.add_argument("--full-render", action="store_true")
    parser.add_argument("--pixels", type=Path, help="Optional per-frame CSV")
    parser.add_argument(
        "--require-clear",
        action="store_true",
        help="Exit nonzero if any arm pixel is visible",
    )
    args = parser.parse_args()
    start = time.monotonic()
    entries = files(args.root)
    if not entries or len({e[0] for e in entries}) != len(entries):
        raise ValueError("Empty bank or duplicate reference path")
    with ExitStack() as stack:
        writer = None
        if args.pixels:
            args.pixels.parent.mkdir(parents=True, exist_ok=True)
            writer = csv.writer(stack.enter_context(args.pixels.open("w", newline="")))
            writer.writerow(["path", "t_s", "arm_pixels", "center_pixels", *NAMES])
        view = View(stack)
        rows = []
        for i, entry in enumerate(entries, 1):
            row = view.check(entry, args.fps, args.full_render, writer)
            rows.append(row)
            if i % 32 == 0 or row["arm_frames"]:
                print(
                    f"{i}/{len(entries)} {row['path']} peak {row['arm_max_pct']}% elapsed {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    totals = {
        "motions": len(rows),
        "motions_with_arms": sum(bool(r["arm_frames"]) for r in rows),
    }
    for key in (
        "frames",
        "rendered_frames",
        "arm_frames",
        "center_frames",
        "center_fully_covered_frames",
        "arm_over_half_frames",
        "arm_pixels",
        "center_pixels",
        "max_arm_pixels",
        "max_center_pixels",
        "arm_max_pct",
        "center_max_pct",
    ):
        totals[key] = (
            max if key.startswith("max_") or key.endswith("_max_pct") else sum
        )(r[key] for r in rows)
    totals["culled_frames"] = totals["frames"] - totals["rendered_frames"]
    report = {
        "mujoco": mj.__version__,
        "fps": args.fps,
        "resolution": [W, H],
        "fov_y_deg": FOV,
        "center": [W // 4, H // 4, 3 * W // 4, 3 * H // 4],
        "full_render": args.full_render,
        "culling_pad_m": PAD,
        "totals": totals,
        "clips": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(totals), f"{time.monotonic() - start:.2f}s", flush=True)
    if args.require_clear and totals["arm_frames"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
