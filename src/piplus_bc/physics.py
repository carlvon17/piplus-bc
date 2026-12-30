"""Batched Pi MuJoCo. Full original visual model for audit, compact for sampling."""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from piplus_bc.robot.course import DEFAULT_BOXES
from piplus_bc.robot.model import (
    EFFORT,
    INITIAL,
    KD,
    KP,
    LIMITS,
    make_model,
    robot_xml,
    set_boxes,
)

from .course import EDITION
from .paths import OUTPUTS

HERE = Path(__file__).resolve().parent
P = ct.c_void_p


@lru_cache(maxsize=2)
def build_extension(src: Path):
    """Build with the headers and dynamic library of the active Python binding."""
    pkg = Path(mj.__file__).resolve().parent
    name = "libmujoco.*.dylib" if sys.platform == "darwin" else "libmujoco.so.*"
    lib = next(pkg.glob(name))
    flags = ["-DPI_SVM_V4"] if EDITION == "v4" and src.name == "pd.cc" else []
    key = hashlib.sha256(
        src.read_bytes() + str(lib).encode() + "".join(flags).encode()
    ).hexdigest()[:16]
    folder = OUTPUTS / "build"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{src.stem}_{key}.so"
    if not target.is_file():
        tmp = target.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            [
                os.getenv("CXX", "c++"),
                "-std=c++17",
                *flags,
                "-O3",
                "-ffp-contract=off",
                "-pthread",
                "-shared",
                "-fPIC",
                "-I",
                str(pkg / "include"),
                str(src),
                str(lib),
                f"-Wl,-rpath,{pkg}",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        os.replace(tmp, target)
    mod = ct.CDLL(str(target))
    if mod.pi_version() != mj.mj_version():
        raise RuntimeError("MuJoCo library mismatch")
    return mod


@lru_cache(maxsize=1)
def native():
    mod = build_extension(HERE / "pd.cc")
    mod.pi_step.argtypes = [
        ct.c_int,
        ct.c_int,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        ct.c_int,
        ct.c_int,
        P,
        P,
    ]
    mod.pi_step.restype = None
    return mod


def compact_xml():
    """Omit non-colliding visual meshes and textures, retain original inertias."""
    root = ET.fromstring(robot_xml())
    for elem in root.findall("asset"):
        root.remove(elem)
    for parent in root.iter():
        for geom in parent.findall("geom"):
            if geom.get("type") == "mesh":
                if not (geom.get("contype") == geom.get("conaffinity") == "0"):
                    raise ValueError("Physical mesh must be retained")
                parent.remove(geom)
            else:
                geom.attrib.pop("material", None)
    return ET.tostring(root, encoding="unicode")


def padded_boxes(boxes):
    """Preserve the original ordering. Inactive slots beyond the carpet."""
    b = np.array(DEFAULT_BOXES, dtype=float)
    arr = np.asarray(boxes, dtype=float).reshape(-1, 7)
    if len(arr) > 3 or np.any(np.diff(arr[:, 0]) <= 0):
        raise ValueError("Expected up to three active boxes in ascending x order")
    b[: 3 - len(arr), 0] = np.arange(3 - len(arr)) - 10.0
    b[3 - len(arr) :] = arr
    return b


def initial_state(start):
    q = INITIAL.copy()
    q[:2] = start[:2]
    q[3:7] = [np.cos(start[2] / 2), 0, 0, np.sin(start[2] / 2)]
    if start[2] == np.pi:
        q[3] = 0.0
    return np.concatenate([q, np.zeros(28)])


class Simulation:
    def __init__(self, n=1, *, full=False, model=None, dt=0.001, workers=None):
        if n <= 0 or n > 4096 or (full or model is not None) and n != 1:
            raise ValueError("Use compact model for batched simulation")
        if dt not in (0.001, 0.002, 0.004, 0.005):
            raise ValueError("Expected an integer submultiple of .02 s")
        self.n = n
        self.substeps = round(0.02 / dt)
        self.workers = max(1, min(n, workers or min(8, os.cpu_count() or 1)))
        self.native = native()
        m = (
            model
            if model is not None
            else (make_model() if full else mj.MjModel.from_xml_string(compact_xml()))
        )
        m.opt.timestep = dt
        if (m.nq, m.nv, m.nu) != (29, 28, 22) or m.body("base_link").id != 1:
            raise ValueError("Expected Pi Plus with active neck")
        np.testing.assert_allclose(m.jnt_range[1:], LIMITS)
        np.testing.assert_allclose(m.actuator_ctrlrange, np.stack((-EFFORT, EFFORT), 1))
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 23))
        import copy

        self.models = [m] + [copy.copy(m) for i in range(n - 1)]
        self.data = [mj.MjData(model) for model in self.models]
        self.ptr_m = np.array([i._address for i in self.models], dtype=np.uintp)
        self.ptr_d = np.array([i._address for i in self.data], dtype=np.uintp)
        self.ids = np.array(
            [m.body(s + "_ankle_roll_link").id for s in ("r", "l")]
            + [m.geom("hb_carpet_collision").id]
            + [m.geom(f"hb_obstacle_geom_{j:02d}").id for j in (1, 2, 3)]
            + [m.body("hb_field").id],
            dtype=np.int32,
        )
        self.kp = np.ascontiguousarray(KP, dtype=np.float64)
        self.kd = np.ascontiguousarray(KD, dtype=np.float64)
        self.counts = np.full(n, -1, dtype=np.int32)
        self.state = np.zeros((n, 57))
        self.stats = np.zeros((n, 24))
        self.boxes = [None] * n

    def reset(self, i, boxes, state=None, *, start=(2.8, 1.25, np.pi), friction=1.0):
        m, d = self.models[i], self.data[i]
        b = padded_boxes(boxes)
        self.counts[i] = len(boxes)
        self.boxes[i] = b.copy()
        set_boxes(m, b)
        m.geom_friction[self.ids[2], 0] = friction
        mj.mj_resetData(m, d)
        self.state[i] = initial_state(start) if state is None else state
        d.qpos[:] = self.state[i, :29]
        d.qvel[:] = self.state[i, 29:]
        mj.mj_forward(m, d)
        self.stats[i].fill(0)

    def step(self, target, audit=False):
        target = np.ascontiguousarray(target, dtype=np.float64).reshape(self.n, 22)
        if np.any(self.counts < 0):
            raise ValueError("All environments must be reset")
        if not (
            np.all(np.isfinite(target))
            and np.all(target >= LIMITS[:, 0] - 5e-7)
            and np.all(target <= LIMITS[:, 1] + 5e-7)
        ):
            raise ValueError("Nonfinite or out of range target")
        target = np.clip(target, *LIMITS.T)
        self.native.pi_step(
            self.n,
            self.workers,
            self.ptr_m.ctypes.data,
            self.ptr_d.ctypes.data,
            self.counts.ctypes.data,
            target.ctypes.data,
            self.kp.ctypes.data,
            self.kd.ctypes.data,
            self.ids.ctypes.data,
            self.substeps,
            int(audit),
            self.state.ctypes.data,
            self.stats.ctypes.data,
        )
        return self.state, self.stats
