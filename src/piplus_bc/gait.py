"""Offline reference authoring for Pi. No part of the planner runs in the actor.

Coordinates are local to the start, +x forward, +y left. A foot waypoint
describes the middle of the sole, not the ankle. Right foot first in arrays.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.linalg import solve_banded

from piplus_bc.robot.model import KD, KP, Q0

DT = 0.020
L1, L2 = 0.1424, 0.140
HIP = 0.0815
SOLE = 0.0272
STAND_Z = 0.0435 + L1 * np.cos(0.25) + L2 * np.cos(0.40) + 0.05 + 0.00035 * np.sin(0.25)
SOLE_X = -0.00035 * np.cos(0.25) + L1 * np.sin(0.25) - L2 * np.sin(0.40) + 0.051 - SOLE
SIDES = np.array([-1, 1])


def ease(u):
    t = np.clip(u, 0, 1)
    return t**3 * (10 + t * (-15 + 6 * t))


def leg_angles(root, soles):
    """Batched analytic IK for flat soles and level pelvis, including hip offset."""
    x, y, z = (soles - root[:, None]).transpose(2, 0, 1)
    x = x + SOLE - 0.051
    y = y - SIDES * HIP
    z = z + 0.05 + 0.0435
    hip_pitch = -0.25
    for _ in range(3):
        dx = x + 0.00035 * np.cos(hip_pitch)
        dz = np.hypot(z - 0.00035 * np.sin(hip_pitch), y)
        ankle_roll = np.arctan2(-y, -z + 0.00035 * np.sin(hip_pitch))
        s, c = np.sin(ankle_roll), np.cos(ankle_roll)
        ck = (dx**2 + dz**2 - L1**2 - L2**2) / (2 * L1 * L2)
        knee = np.arccos(np.clip(ck, -0.9999, 0.9999))
        pitch = np.arctan2(-dx, dz) - np.arctan2(L2 * np.sin(knee), L1 + L2 * ck)
        cp, sp = np.cos(pitch), np.sin(pitch)
        hip_pitch = np.arctan2(sp, c * cp)
    hip_roll = np.arcsin(-s * cp)
    thigh = np.arctan2(-s * sp, c)
    ankle_pitch = -knee - pitch
    return np.stack(
        [hip_pitch, hip_roll, thigh, knee, ankle_pitch, ankle_roll], -1
    ).reshape(-1, 12)


@dataclass(frozen=True)
class Gait:
    step: float = 0.082
    frames: int = 20
    double: int = 6
    lift: float = 0.023
    width: float = 0.068
    height: float = 0.340
    sway: float = 0.012
    zmp_x: float = 0.0054
    start: int = 39
    end: int = 41
    clearance: float = 0.123
    shoulder: float = 1.81
    plateau: float = 0.124
    widen: float = 0.016
    first: int = 0
    exit_span: float | None = None
    # One interval per arm. Lower the final arm on the stopping clock even
    # on a short route where the spine never gets 56 cm past the last box.
    single_lift: bool = False


def foot_plan(distance, turn, boxes, gait):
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
            end = bx - gait.plateau
            dest = -np.sign(by) * gait.clearance
            u = np.clip((x - begin) / (end - begin), 0.0, 1.0)
            lat += (dest - side) * u * u * (3 - 2 * u)
            last, side = bx + gait.plateau, dest
        if last > 0:
            # Offline only. A short exit from the last box gives the policy a
            # common braking cue even when the box is behind the head camera.
            if gait.exit_span is not None:
                last = max(last, distance - gait.exit_span)
            u = np.clip((x - last) / (distance - last), 0.0, 1.0)
            lat -= side * u * u * (3 - 2 * u)
        return lat

    # Start and finish with both feet under the standing pose.
    for i in range(count):
        swing = (gait.first + i) % 2
        start = gait.start + i * gait.frames
        end = start + gait.frames
        begin = start + gait.double
        x = min(i + 1, steps) * distance / steps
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
    lifts = np.zeros((n, 2))
    for i, (bx, by, w, h) in enumerate(boxes):
        side = 0 if by < 0 else 1
        # Lift on approach, keep elbow above the lip until the wrist has passed.
        approach = ease((root[:, 0] - bx + 0.63) / 0.29)
        clear = ease((bx + 0.56 - root[:, 0]) / 0.20)
        if (gait.single_lift or gait.exit_span is not None) and i == len(boxes) - 1:
            # Keep the near arm clear until the last two steps, then lower
            # it on the same schedule as the double-support stop.
            clear = ease((t_end + 12 - frame) / 48)
        lifts[:, side] = np.maximum(lifts[:, side], approach * clear)
    if gait.single_lift:
        # Preserve the first rise and the final descent independently per arm.
        # Fill dips between same-side boxes, including a box on the other
        # side in between. The offline planner knows the full route.
        lifts = np.minimum(
            np.maximum.accumulate(lifts, axis=0),
            np.maximum.accumulate(lifts[::-1], axis=0)[::-1],
        )
    for side in range(2):
        arm = 12 + 4 * side
        lift = lifts[:, side]
        q[:, arm] = np.minimum(q[:, arm], -gait.shoulder * lift)
        q[:, arm + 1] += SIDES[side] * 0.12 * lift
        q[:, arm + 3] += 0.23 * lift
    return root, foot, load, q


def dynamics(model, data, pos, vel, acc):
    """Required generalized forces of an unconstrained robot, including rotor inertia."""
    data.qpos[:], data.qvel[:], data.qacc[:] = pos, vel, acc
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    mj.mj_comVel(model, data)
    force = np.empty(28)
    mj.mj_rne(model, data, 1, force)
    return force + model.dof_armature * acc + model.dof_damping * vel


def jac_feet(model, data, feet):
    J = np.empty((2, 6, 28))
    for i, body in enumerate(feet):
        mj.mj_jacBody(model, data, J[i, :3], J[i, 3:], body)
    return J


@dataclass
class Plan:
    pose: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    feet: np.ndarray
    load: np.ndarray
    zmp: np.ndarray
    wrenches: np.ndarray
    target: np.ndarray


def plan(
    model, distance=1.30, turn=0.0, boxes=(), gait=Gait(), niter=8, *, schedule=None
):
    """Iteratively solve for the base motion enforcing desired pressure centers.

    Use full rigid-body inverse dynamics to measure ZMP. A banded inverted-
    pendulum update adjusts the base translations while keeping both feet fixed.
    """
    root, foot, load, q = (
        foot_plan(distance, turn, boxes, gait) if schedule is None else schedule
    )
    data = mj.MjData(model)
    feet = [model.body(a + "_ankle_roll_link").id for a in ("r", "l")]
    n = len(q)
    # Transfer net center of pressure from the old stance to the new one.
    desired = (foot[:, :, :2] * load[..., None]).sum(1)
    desired[:, 0] += gait.zmp_x
    desired[:, 1] -= gait.sway * (load @ SIDES)
    if not distance:
        desired[:, 1] = root[:, 1]
    pose = np.zeros((n, 29))
    pose[:, 3] = 1.0
    inv = np.zeros((n, 28))
    J = np.empty((n, 2, 6, 28))
    for i in range(niter + 1):
        pose[:, :3] = root
        pose[:, 7:] = q
        pose[:, 7:19] = leg_angles(root, foot)
        arr = np.delete(pose, 3, axis=1)
        vel = np.gradient(arr, DT, axis=0)
        acc = np.diff(np.pad(arr, ((1, 1), (0, 0)), mode="edge"), n=2, axis=0) / DT**2
        for k in range(n):
            inv[k] = dynamics(model, data, pose[k], vel[k], acc[k])
            if i == niter:
                J[k] = jac_feet(model, data, feet)
        zmp = (
            root[:, :2]
            + (inv[:, [4, 3]] * [-1, 1] - root[:, 2, None] * inv[:, :2])
            / inv[:, 2, None]
        )
        if i < niter:
            # Central second difference, zero-velocity end conditions.
            s = 0.031 / DT**2
            ab = np.tile(np.array([-s, 0.83 + 2 * s, -s])[:, None], (1, n))
            ab[1, [0, -1]] -= s
            root[:, :2] += 0.93 * solve_banded((1, 1), ab, desired - zmp)
    F = inv[:, :3]
    ankle = foot + [SOLE, 0, 0.05]
    f = load[:, :, None] * F[:, None]
    offset = (ankle * load[..., None]).sum(1) - root
    moment = inv[:, 3:6] - np.cross(offset, F)
    wrench = np.concatenate((f, load[:, :, None] * moment[:, None]), axis=-1)
    tau = inv[:, 6:] - np.einsum("tbkj,tbk->tj", J[:, :, :, 6:], wrench)
    command = pose[:, 7:] + (tau + vel[:, 6:] * KD) / KP
    return Plan(pose, vel, acc, foot, load, zmp, wrench, command)
