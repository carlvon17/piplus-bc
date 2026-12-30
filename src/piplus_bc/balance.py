"""Finite-horizon whole-body balance used only during reference generation."""

import mujoco as mj
import numpy as np

from piplus_bc.robot.model import KD, KP, LIMITS

from .gait import Plan, dynamics, jac_feet

NV = 28
IDENTITY = np.eye(NV)
# qpos indices corresponding to non-root joints. Integrated root orientation
# errors are in the local rotation tangent, never quaternion differences.
E = np.eye(2 * NV)


def linearize(m, d, feet, p, k, full=True):
    """Constrained inverse dynamics around the planned gait.

    Solve the linearized stance constraints jointly with incremental actuator
    forces. Only a local approximation for designing feedback. All actual
    motion and actuator efforts come from the original MuJoCo physics.
    """
    x, v, a, w = p.pose[k], p.vel[k], p.acc[k], p.wrenches[k]
    free = dynamics(m, d, x, v, a)
    mj.mj_makeM(m, d)
    mat = np.empty((NV, NV))
    try:
        mj.mj_fullM(m, d, mat)
    except TypeError:
        mj.mj_fullM(m, mat, d.qM)
    J = jac_feet(m, d, feet)
    Jflat = J.reshape(12, NV)
    base = free - w.ravel() @ Jflat
    grad = np.zeros((NV, 2 * NV))
    eps = 1e-6
    if full:
        for i in range(3, NV):
            t = x.copy()
            mj.mj_integratePos(m, t, IDENTITY[i], eps)
            u = dynamics(m, d, t, v, a)
            j = jac_feet(m, d, feet).reshape(12, NV)
            grad[:, i] = (u - w.ravel() @ j - base) / eps
        for i in range(3, NV):
            grad[:, i + NV] = (dynamics(m, d, x, v + IDENTITY[i] * eps, a) - free) / eps
    grad[6:, :NV] += np.diag(KP) @ IDENTITY[6:]
    grad[6:, NV:] += np.diag(KD) @ IDENTITY[6:]
    rhs = np.column_stack((-grad, IDENTITY[:, 6:] * KP))
    active = p.load[k] > 0.04
    j = J[active].reshape(-1, NV)
    # Critical contact relaxation. In-plane foot translation and yaw are free
    # to keep their current offset when a foot lands away from its waypoint.
    rate = np.tile([95.0, 95.0, 92.0, 58.0, 62.0, 58.0], active.sum())
    stiffness = np.tile([0.0, 0.0, 92.0, 45.0, 52.0, 0.0], active.sum())
    rhs_contact = np.column_stack(
        (
            -(stiffness[:, None] ** 2) * j,
            -(1.65 * rate[:, None]) * j,
            np.zeros((len(j), 22)),
        )
    )
    KKT = np.block([[mat, -j.T], [j, np.zeros((len(j), len(j)))]])
    answer = np.linalg.solve(KKT, np.vstack((rhs, rhs_contact)))
    # Piecewise constant motor targets at 50 Hz and PD torques at 1 kHz.
    A = np.eye(78)
    A[NV : 2 * NV] += 0.001 * answer[:NV]
    A[:NV] += 0.001 * A[NV : 2 * NV]
    trans = np.linalg.matrix_power(A, 20)[: 2 * NV]
    return trans[:, : 2 * NV], trans[:, 2 * NV :], Jflat, answer[NV:]


def feedback(m, p: Plan, full=True):
    data = mj.MjData(m)
    feet = [m.body(s + "_ankle_roll_link").id for s in ("r", "l")]
    n = len(p.pose)
    gain = np.zeros((n, 22, 2 * NV))
    P = np.zeros((2 * NV, 2 * NV))
    qscale = np.r_[
        [0.012, 0.009, 0.012, 0.040, 0.04, 0.036],
        np.full(12, 0.070),
        np.full(8, 0.115),
        [0.10, 0.10],
    ]
    vscale = np.r_[
        [0.085, 0.075, 0.115, 0.5, 0.5, 0.45],
        np.full(12, 1.7),
        np.full(8, 2.0),
        [1.6, 1.6],
    ]
    Q0 = np.diag(1 / np.r_[qscale, vscale] ** 2)
    R = np.diag(1 / np.r_[np.full(12, 0.110), np.full(8, 0.105), [0.065, 0.065]] ** 2)
    for k in range(n - 1, -1, -1):
        A, B, J, D = linearize(m, data, feet, p, k, full=full)
        Q = Q0.copy()
        j = J / np.tile([0.006, 0.005, 0.004, 0.065, 0.065, 0.053], 2)[:, None]
        Q[:NV, :NV] += j.T @ j
        Q[NV:, NV:] += (j.T @ j) * 0.001
        # CoP and friction margins shrink near lift-off and touch-down.
        d = D / np.tile([22, 22, 55, 1.3, 3.5, 1.65], D.shape[0] // 6)[:, None]
        L = d.T @ d
        H = B.T @ P
        cross = H @ A + L[56:, :56]
        gain[k] = -np.linalg.solve(R + H @ B + L[56:, 56:], cross)
        P = Q + L[:56, :56] + A.T @ P @ A + cross.T @ gain[k]
        P = 0.5 * (P + P.T)
    return gain


def local_state(qpos, qvel, origin):
    """Express a world state headed toward -x in the entrance frame."""
    x, v = qpos.copy(), qvel.copy()
    x[:2] = origin - x[:2]
    v[:2] *= -1
    x[3:7] = [x[6], x[5], -x[4], -x[3]]
    return x, v


def controller(m, p, gain, k, x, v):
    err = np.empty(56)
    mj.mj_differentiatePos(m, err[:28], 1.0, p.pose[k], x)
    err[28:] = v - p.vel[k]
    ff = 0.5 * (p.target[k] + p.target[min(k + 1, len(gain) - 1)])
    return np.clip(ff + gain[k] @ err, *LIMITS.T)
