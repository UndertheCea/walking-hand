"""CoM-velocity force MPC: allocate tip GRFs, map to joint position offsets.

Hierarchy
---------
1. CoM PD tracks a desired forward velocity (and regulates lateral / height).
2. A small-horizon QP (instantaneous SRBD) chooses stance fingertip GRFs.
3. ``τ = Jᵀ F`` then ``Δq ≈ τ / kp`` for the position actuators.

No QP solver dependency: unconstrained least-squares + friction-cone projection.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ForceMPCGains:
    # CoM velocity / position tracking (world frame).
    vx_des: float = 0.025  # m/s forward
    vy_des: float = 0.0
    kp_vx: float = 4.0
    kp_vy: float = 8.0
    kp_vz: float = 15.0
    ax_max: float = 0.35  # saturate CoM accel command
    ay_max: float = 0.50
    az_max: float = 0.80
    # Soft absolute lateral CoM hold (com-in-support y).
    kp_cy: float = 20.0
    kd_cy: float = 3.0
    # Height hold (palm / CoM z proxy).
    z_des: float = 0.10
    # Orientation wrench about CoM (roll/pitch/yaw).
    pitch_ref: float = 1.20  # settled spatial tall stand (~1.20, not keyframe 0.84)
    kp_roll: float = 1.4
    kd_roll: float = 0.18
    kp_pitch: float = 0.35
    kd_pitch: float = 0.06
    kp_yaw: float = 0.3
    kd_yaw: float = 0.04
    # Contact / friction.
    mu: float = 0.7
    fz_min: float = 0.20
    # Regularize toward equal load share.
    w_force: float = 0.08
    w_equal: float = 0.04
    # Position-actuator mapping τ = kp (q_des - q); model default kp=8.
    actuator_kp: float = 8.0
    max_dq: float = 0.06
    force_scale: float = 0.45  # blend of τ=JᵀF into the position command
    # Projection iterations for the friction cone.
    proj_iters: int = 8


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def desired_com_wrench(
    *,
    mass: float,
    com_vel: np.ndarray,
    com_rel: np.ndarray,
    palm_height: float,
    roll: float,
    pitch: float,
    yaw: float,
    gyro_palm: np.ndarray,
    gains: ForceMPCGains,
    gravity: float = 9.81,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (F_des, tau_des) in world frame for the SRBD CoM task."""
    g = gains
    vx, vy, vz = float(com_vel[0]), float(com_vel[1]), float(com_vel[2])
    cy = float(com_rel[1])

    ax = float(np.clip(g.kp_vx * (g.vx_des - vx), -g.ax_max, g.ax_max))
    ay = float(
        np.clip(
            g.kp_vy * (g.vy_des - vy) - g.kp_cy * cy - g.kd_cy * vy,
            -g.ay_max,
            g.ay_max,
        )
    )
    az = float(
        np.clip(
            g.kp_vz * (g.z_des - palm_height) - 0.5 * g.kp_vz * vz,
            -g.az_max,
            g.az_max,
        )
    )

    # Σ F = m (a - g_vec) with g_vec = (0,0,-g) → F_z includes weight.
    F = mass * np.array([ax, ay, az + gravity], dtype=np.float64)

    # Palm gyro is in palm frame; use as cheap angular-rate proxy about CoM.
    wx, wy, wz = float(gyro_palm[0]), float(gyro_palm[1]), float(gyro_palm[2])
    tau = np.array(
        [
            -g.kp_roll * roll - g.kd_roll * wx,
            -g.kp_pitch * (pitch - g.pitch_ref) - g.kd_pitch * wy,
            -g.kp_yaw * yaw - g.kd_yaw * wz,
        ],
        dtype=np.float64,
    )
    return F, tau


def allocate_grfs(
    tip_pos: np.ndarray,
    com: np.ndarray,
    stance: np.ndarray,
    F_des: np.ndarray,
    tau_des: np.ndarray,
    gains: ForceMPCGains,
) -> np.ndarray:
    """Solve stance tip forces. ``stance`` is a bool mask over tips.

    Returns (n_tips, 3) world-frame GRFs (zeros on swing tips).
    """
    tip_pos = np.asarray(tip_pos, dtype=np.float64)
    n = tip_pos.shape[0]
    out = np.zeros((n, 3), dtype=np.float64)
    idx = np.flatnonzero(stance)
    if idx.size == 0:
        return out

    r = tip_pos[idx] - com[None, :]
    n_c = idx.size
    # A f ≈ [F; tau], f stacked contact forces.
    A = np.zeros((6, 3 * n_c), dtype=np.float64)
    for k in range(n_c):
        A[0:3, 3 * k : 3 * k + 3] = np.eye(3)
        A[3:6, 3 * k : 3 * k + 3] = _skew(r[k])
    b = np.concatenate([F_des, tau_des])

    # Prefer equal vertical share as a soft prior.
    f_ref = np.zeros(3 * n_c)
    f_ref[2::3] = float(F_des[2]) / n_c

    H = A.T @ A + gains.w_force * np.eye(3 * n_c)
    # Equalize Fz across contacts.
    for k in range(n_c):
        for j in range(k + 1, n_c):
            e = np.zeros(3 * n_c)
            e[3 * k + 2] = 1.0
            e[3 * j + 2] = -1.0
            H += gains.w_equal * np.outer(e, e)
    rhs = A.T @ b + gains.w_force * f_ref
    try:
        f = np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        f = np.linalg.lstsq(H, rhs, rcond=None)[0]

    # Project each contact onto a friction pyramid / cone.
    mu = gains.mu
    fz_min = gains.fz_min
    for _ in range(gains.proj_iters):
        for k in range(n_c):
            fx, fy, fz = f[3 * k : 3 * k + 3]
            fz = max(float(fz), fz_min)
            lim = mu * fz
            fx = float(np.clip(fx, -lim, lim))
            fy = float(np.clip(fy, -lim, lim))
            # Re-scale tangential if outside circular cone.
            tang = np.hypot(fx, fy)
            if tang > lim and tang > 1e-9:
                s = lim / tang
                fx *= s
                fy *= s
            f[3 * k : 3 * k + 3] = (fx, fy, fz)
        # One LS pull-back toward the dynamics residual (keeps cone projection soft).
        f = f - np.linalg.lstsq(H, H @ f - rhs, rcond=None)[0]
        for k in range(n_c):
            fx, fy, fz = f[3 * k : 3 * k + 3]
            fz = max(float(fz), fz_min)
            lim = mu * fz
            fx = float(np.clip(fx, -lim, lim))
            fy = float(np.clip(fy, -lim, lim))
            tang = np.hypot(fx, fy)
            if tang > lim and tang > 1e-9:
                s = lim / tang
                fx *= s
                fy *= s
            f[3 * k : 3 * k + 3] = (fx, fy, fz)
        break  # one LS + final projection is enough at 50 Hz

    for k, i in enumerate(idx):
        out[i] = f[3 * k : 3 * k + 3]
    return out


def grfs_to_joint_delta(
    tip_jacobians: np.ndarray,
    grfs: np.ndarray,
    gains: ForceMPCGains,
) -> np.ndarray:
    """Map tip GRFs to actuated-joint position offsets via τ = Jᵀ F, Δq = τ / kp.

    ``tip_jacobians``: (n_tips, 3, n_act)
    ``grfs``: (n_tips, 3) world forces applied *by the tip on the world*
              (GRF). The force on the finger is -GRF, so τ = Jᵀ (-F_grf).
    """
    n_act = tip_jacobians.shape[2]
    tau = np.zeros(n_act, dtype=np.float64)
    for i in range(grfs.shape[0]):
        # Joint torque to produce tip force on the environment = Jᵀ F_grf
        # (MuJoCo jac maps dq -> tip vel; virtual work: τ·dq = F·(J dq)).
        tau += tip_jacobians[i].T @ grfs[i]
    dq = gains.force_scale * tau / max(gains.actuator_kp, 1e-6)
    return np.clip(dq, -gains.max_dq, gains.max_dq)


def cubic_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, u: float) -> np.ndarray:
    """Cubic Bézier curve, u in [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    um = 1.0 - u
    return (um**3) * p0 + 3 * (um**2) * u * p1 + 3 * um * (u**2) * p2 + (u**3) * p3


def swing_bezier(
    start: np.ndarray,
    land: np.ndarray,
    u: float,
    height: float,
) -> np.ndarray:
    """Swing fingertip path: cubic Bézier with mid clearance ``height``."""
    p0 = np.asarray(start, dtype=np.float64).copy()
    p3 = np.asarray(land, dtype=np.float64).copy()
    mid = 0.5 * (p0 + p3)
    # Control points lift early and stay high into late swing (clear scrape).
    p1 = p0 + np.array([0.15 * (p3[0] - p0[0]), 0.15 * (p3[1] - p0[1]), height])
    p2 = p3 + np.array([-0.05 * (p3[0] - p0[0]), -0.05 * (p3[1] - p0[1]), height])
    # Keep mid laterally on the chord.
    p1[1] = mid[1]
    p2[1] = mid[1]
    return cubic_bezier(p0, p1, p2, p3, u)
