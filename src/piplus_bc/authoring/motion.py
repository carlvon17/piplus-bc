"""Offline clearance study for the Pi V4 AnyTO box layouts.
Body yaw and lean are solved with both foot frames level. Each stance foot
retains its heading. Time head turns to the obstacle approach.
"""

import json

import mujoco as mj
import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from piplus_bc.gait import (
    DT,
    HIP,
    L1,
    L2,
    SIDES,
    SOLE,
    SOLE_X,
    STAND_Z,
    Plan,
    dynamics,
    ease,
    jac_feet,
)
from piplus_bc.robot.model import KD, KP, LIMITS, Q0

from ..paths import AUTHORING

base = json.loads((AUTHORING / "params.json").read_text())


def inverse(root, foot, B):
    n = len(root)
    vec = (
        foot
        - root[:, None]
        + [SOLE - 0.051, 0, 0.05]
        - (B @ np.array([[0, -HIP, -0.0435], [0, HIP, -0.0435]]).T).transpose(0, 2, 1)
    )
    P = np.full((n, 2), -0.25)
    for _ in range(4):
        v = vec + 0.00035 * (
            B[:, :, 0][:, None, :] * np.cos(P)[:, :, None]
            - B[:, :, 2][:, None, :] * np.sin(P)[:, :, None]
        )
        x, y, z = v.transpose(2, 0, 1)
        Bx = np.arctan2(-y, -z)
        dz = np.hypot(y, z)
        ck = (x * x + dz * dz - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        knee = np.arccos(np.clip(ck, -0.9999, 0.9999))
        P0 = np.arctan2(-x, dz) - np.arctan2(L2 * np.sin(knee), L1 + L2 * ck)
        sx, cx, sp, cp = np.sin(Bx), np.cos(Bx), np.sin(P0), np.cos(P0)
        zero = np.zeros_like(x)
        tmp = np.stack(
            (cp, zero, sp, -sx * sp, cx, sx * cp, -cx * sp, -sx, cx * cp), axis=-1
        ).reshape(n, 2, 3, 3)
        Z = B.transpose(0, 2, 1)[:, None] @ tmp
        P = np.arctan2(Z[..., 0, 2], Z[..., 2, 2])
    U = -np.arcsin(np.clip(Z[..., 1, 2], -1, 1))
    T = np.arctan2(Z[..., 1, 0], Z[..., 1, 1])
    return np.stack((P, U, T, knee, -P0 - knee, Bx), axis=2).reshape(n, 12), ck


def arms(t, name):
    with np.load(AUTHORING / name / "arc.npz") as z:
        assert json.loads((AUTHORING / name / "receipt.json").read_text())["ok"]
        return np.stack([np.interp(t, z["t"], col) for col in z["Q"][:, 19:27].T], 1)


def foot_plan(distance, turn, boxes, gait, opt):
    """Create a support schedule. boxes = (forward, left, half width, height)."""
    steps = max(1, round(distance / gait.step)) if distance else 0
    count = steps + 1 if steps else 0
    n = gait.start + count * gait.frames + gait.end + 1
    frame = np.arange(n)
    foot = np.zeros((n, 2, 3))
    foot[..., 0] = SOLE_X
    foot[..., 1] = SIDES * HIP
    load = np.full((n, 2), 0.5)
    q = np.tile(Q0, (n, 1))
    root = np.zeros((n, 3))
    root[:, 2] = STAND_Z
    if not steps:
        root[:, 1] = (
            0.008
            * np.sin(np.pi * 2 * frame / (n - 1))
            * np.sin(np.pi * frame / (n - 1)) ** 2
        )
        return root, foot, load, q

    def center(x):
        lat = turn * ease(x / distance)
        last, side = 0.0, 0.0
        for bx, by, w, _ in boxes:
            reach = min(0.48, 0.83 * bx)
            begin = max(last, bx - reach) if last == 0 else last
            end = bx - gait.plateau - opt.get("shift", 0)
            dest = -np.sign(by) * gait.clearance
            dest += turn * (1 - ease(bx / distance))
            u = np.clip((x - begin) / (end - begin), 0.0, 1.0)
            lat += (dest - side) * u * u * (3 - 2 * u)
            last, side = bx + gait.plateau - opt.get("shift", 0), dest
        if last > 0:
            # Offline only. A short exit from the last box gives the policy a
            # common braking cue even when the box is behind the head camera.
            if gait.exit_span is not None:
                last = max(last, distance - gait.exit_span)
            u = np.clip((x - last) / (distance - last), 0.0, 1.0)
            lat -= side * u * u * (3 - 2 * u)
        return lat

    # Allocate more steps to side changes while shortening straight sections.
    path = np.linspace(0, distance, 2011)
    density = np.sqrt(1 + (opt.get("bend", 0) * np.gradient(center(path), path)) ** 2)
    cost = np.r_[0, np.cumsum((density[1:] + density[:-1]) * 0.5)]
    knots = np.interp(np.linspace(0, cost[-1], steps + 1), cost, path)
    for i in range(count):
        swing = (gait.first + i) % 2
        start = gait.start + i * gait.frames
        end = start + gait.frames
        begin = start + gait.double
        x = knots[min(i + 1, steps)]
        width = gait.width if i < steps - 1 else HIP
        if i < steps - 1:
            width += gait.widen * min(
                1.0, abs(center(x + 0.055) - center(x - 0.055)) / 0.062
            )
        dest = np.array([x + SOLE_X, center(x) + SIDES[swing] * width, 0.0])
        u = np.clip((frame - begin) / (end - begin), 0, 1)
        foot[:, swing] += ease(u)[:, None] * (dest - foot[begin, swing])
        foot[:, swing, 2] += gait.lift * (4 * u * (1 - u)) ** 3
        transfer = ease((frame - start) / gait.double)
        load += transfer[:, None] * (np.eye(2)[1 - swing] - load[start])
    t_end = gait.start + count * gait.frames
    load += ease((frame - t_end) / gait.double)[:, None] * (0.5 - load[t_end])
    bend = ease((frame - 19) / (gait.start + gait.double - 19)) * ease(
        (t_end + 21 - frame) / 21
    )
    root[:, 2] += (gait.height - STAND_Z) * bend
    root[:, :2] = foot[:, :, :2].mean(1) - [SOLE_X, 0]
    return root, foot, load, q


def gen(model, s, g, opt):
    root, foot, load, q = foot_plan(*s.command[:2], s.local_boxes, g, opt)
    n = len(root)
    side = np.zeros(n)
    x = root[:, 0].copy()
    b = s.local_boxes
    last, prev = 0.0, 0.0
    for i, (bx, by, _, _) in enumerate(b):
        dst = np.sign(by)
        reach = min(0.5, bx * 0.84)
        end = bx - opt.get("d", 0.145)
        begin = max(0.0, bx - reach) if not i else last
        u = np.clip((x - begin) / (end - begin), 0, 1)
        side = side + (dst - (0 if not i else prev)) * ease(u)
        last = bx + opt.get("d", 0.145)
        prev = dst
    if len(b):
        side = side - prev * ease((x - last) / (s.command[0] - last))

    side = gaussian_filter1d(side, opt.get("tau", 7))
    Y = -np.radians(opt.get("yaw", 0)) * side
    L = np.radians(opt.get("roll", 0)) * side

    time = np.arange(n) * DT
    q[:, 12:20] = arms(np.minimum(time, time[-1] - time) - 0.12, opt["arc"])
    q[:, 20] = np.radians(opt["look"]) * side
    q[:, 21] += np.radians(opt["pitch"]) * gaussian_filter1d(np.abs(side), 4)
    if "track" in opt:
        ya, yb, pa, pb, delay = opt["track"]
        delayed_side = np.interp(np.arange(n) - delay, np.arange(n), side)
        dl = gaussian_filter1d(np.abs(delayed_side), 4)
        q[:, 20] = np.radians(((ya + yb) * delayed_side + (ya - yb) * dl) / 2)
        q[:, 21] += gaussian_filter1d(
            (np.radians(np.where(delayed_side >= 0, pa, pb)) - Q0[-1])
            * np.abs(delayed_side),
            4,
        )
    if opt.get("watch"):
        # Keep a box in frame on the approach, then return to the lane.
        # The transition is timed relative to the planned crossing.
        before, after, rise, ay, by, pa, pb = opt["watch"]
        for bx, by_box, _, _ in b:
            t0 = np.interp(bx, x, time)
            left = by_box > 0
            target = np.radians([ay if left else -by, pa if left else pb])
            u = ease((time - t0 + before) / rise) * ease((t0 + after - time) / rise)
            q[:, 20:22] += u[:, None] * (target - q[:, 20:22])
    if opt.get("glance"):
        u = ease((time - time[-1] + opt.get("tail", 2.72)) / 0.64) * ease(
            (time[-1] - time) / 0.56
        )
        q[:, 20:22] += u[:, None] * (np.radians(opt["glance"]) - q[:, 20:22])
    rot = R.from_euler("ZX", [*zip(Y, L)])
    B = rot.as_matrix()
    feet = [model.body(a + "_ankle_roll_link").id for a in ("r", "l")]
    data = mj.MjData(model)
    desired = (foot[:, :, :2] * load[..., None]).sum(1)
    desired[:, 0] += g.zmp_x
    desired[:, 1] -= g.sway * (load @ SIDES)
    pose = np.zeros((n, 29))
    pose[:, 3:7] = rot.as_quat()[:, [3, 0, 1, 2]]
    pose[:, 7:] = q
    ang = np.gradient(Y, DT)
    w = np.stack([np.gradient(L, DT), np.sin(L) * ang, np.cos(L) * ang], axis=1)
    inv = np.zeros((n, 28))
    J = np.empty((n, 2, 6, 28))
    niter = opt.get("iter", 8)
    for i in range(niter + 1):
        pose[:, :3] = root
        pose[:, 7:19], ck = inverse(root, foot, B)
        arr = np.concatenate((root, np.zeros((n, 3)), pose[:, 7:]), axis=-1)
        vel = np.gradient(arr, DT, axis=0)
        acc = np.diff(np.pad(arr, ((1, 1), (0, 0)), mode="edge"), n=2, axis=0) / DT**2
        vel[:, 3:6] = w
        acc[:, 3:6] = np.gradient(w, DT, axis=0)
        for k in range(n):
            inv[k] = dynamics(model, data, pose[k], vel[k], acc[k])
            if i == niter:
                J[k] = jac_feet(model, data, feet)
        inv[:, 3:6] = np.einsum("tij,tj->ti", B, inv[:, 3:6])
        zmp = (
            root[:, :2]
            + (inv[:, [4, 3]] * [-1, 1] - root[:, 2, None] * inv[:, :2])
            / inv[:, 2, None]
        )
        if i < niter:
            u = 0.031 / DT**2
            ab = np.tile(np.array([-u, 0.83 + 2 * u, -u])[:, None], (1, n))
            ab[1, [0, -1]] -= u
            root[:, :2] += 0.93 * solve_banded((1, 1), ab, desired - zmp)
    F = inv[:, :3]
    ankle = foot + [SOLE, 0, 0.05]
    f = load[:, :, None] * F[:, None]
    offset = (ankle * load[..., None]).sum(1) - root
    moment = inv[:, 3:6] - np.cross(offset, F)
    wrench = np.concatenate((f, load[:, :, None] * moment[:, None]), axis=-1)
    tau = inv[:, 6:] - np.einsum("tbkj,tbk->tj", J[:, :, :, 6:], wrench)
    command = pose[:, 7:] + (tau + vel[:, 6:] * KD) / KP
    info = {
        "ck": ck.max(),
        "v": max(
            (pose[:, 7:] - LIMITS[:, 1]).max(), (LIMITS[:, 0] - pose[:, 7:]).max()
        ),
        "zmp": abs(desired - zmp).max(),
    }
    return Plan(pose, vel, acc, foot, load, zmp, wrench, command), info
