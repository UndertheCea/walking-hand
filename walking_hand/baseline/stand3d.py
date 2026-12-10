"""3D lean / CoM balance controller for planar, roll-enabled, and free bases.

Uses nine actuators (index/middle/ring × MCP abd/flex + PIP).

Control law (joint-space PD + Jacobian task terms), evaluated at 50 Hz via the env:

1. Orientation: regulate palm-frame gravity toward the pitched stand reference
   (same idea as ``Stand2DController``), with explicit roll/pitch PD.
2. CoM: push the horizontal CoM toward the support tip centroid via J_tip.
3. Contact: optional load equalization across tips (off by default for tall spatial).
4. Stance width: soft task on tip y-separation using abd columns.

Observation: v1/v2 layouts with n=9 actuators; when the env is available it prefers
MuJoCo state (``set_env``) for Jacobians / CoM.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from walking_hand.baseline.stand2d import (
    CTRL_HI,
    CTRL_LO,
    N_ACT,
    STAND_CTRL,
    STAND_G_PALM,
    action_to_ctrl,
    ctrl_to_action,
)

# Tall unlocked three-finger stand (~10 cm) without pitch-limit support.
# Index/middle from Austin planar fingertip-balance pose; ring from spatial triangle.
# (Old wide-abd spatial pose tipped over once root_pitch range was removed.)
SPATIAL_STAND_CTRL = np.array(
    [
        -0.0696, 0.7723, 0.0860,
        -0.1107, 1.0872, 0.1367,
        -0.1443, 0.8079, 0.0371,
    ],
    dtype=np.float64,
)
SPATIAL_STAND_G_PALM = STAND_G_PALM.copy()  # pitch ≈ 0.7815

# Obs layout for n=9: q(9)+qd(9)+g(3)+gyro(3)+v(3)+h(1)+prev(9) = 37 core.
_CORE = 2 * N_ACT + 10 + N_ACT  # 37
_G_PALM = slice(2 * N_ACT, 2 * N_ACT + 3)
_GYRO = slice(2 * N_ACT + 3, 2 * N_ACT + 6)
_HEIGHT = 2 * N_ACT + 9
_PREV = slice(_HEIGHT + 1, _HEIGHT + 1 + N_ACT)
# v2 extras after core
_ROLL_PITCH = slice(_CORE, _CORE + 2)
_COM_REL = slice(_CORE + 2, _CORE + 4)
_CONTACT = slice(_CORE + 4, _CORE + 7)  # 3 tips


@dataclass
class Stand3DGains:
    """Gains tuned for unlocked ``spatial`` tall stand (palm ~10 cm).

    Aggressive CoM/Jacobian corrections collapse into a palm-on-floor crouch.
    Prefer mild lean/roll/yaw + one-sided height hold so the palm stays high
    until a real tip-over, rather than "surviving" with the wrist on the ground.
    """

    # Near open-loop on the stable Austin-like pose; tiny roll/yaw damp only.
    # Strong pitch/height feedback overshoots into a palm crouch on v4.
    k_pitch_mcp: float = 0.08
    k_pitch_pip: float = 0.04
    k_roll_abd: float = 0.10
    k_roll_mcp: float = 0.04
    k_gyro_pitch: float = 0.02
    k_gyro_roll: float = 0.05
    # Extra roll PD on lean_y / omega_x only (not absolute pitch — stand is pitched).
    kp_roll: float = 0.10
    kd_roll: float = 0.06
    kd_pitch: float = 0.01
    # Absolute pitch hold toward fingertip-balance keyframe (~0.7815).
    pitch_ref: float = 0.7815
    kp_pitch_hold: float = 0.05
    kd_pitch_hold: float = 0.02
    # Yaw hold when root_yaw is unlocked (spatial / free).
    kp_yaw_abd: float = 0.08
    kd_yaw: float = 0.04
    # CoM in support — leave off for tall spatial (see jacobian_modes).
    k_com_x: float = 0.0
    k_com_y: float = 0.0
    k_com_xd: float = 0.0
    k_com_yd: float = 0.0
    # Stance width (desired tip y-separation, m).
    target_stance_width: float = 0.038
    k_stance: float = 0.0
    # Contact load shift. Keep 0 on tall spatial: equalization / one-finger bias
    # flexes the light MCP and prevents the index from re-planting after settle.
    k_contact_mcp: float = 0.0
    # Height hold off: pose already holds ~10 cm; k_height>0 crouches this stand.
    target_height: float = 0.10
    k_height_mcp: float = 0.0
    k_height_pip: float = 0.0
    # Limits.
    max_delta: float = 0.08
    jac_damping: float = 1e-3
    # Jacobian CoM/stance tasks off for tall spatial (they drive palm-floor crouch).
    jacobian_modes: tuple = ()


class Stand3DController:
    """Nine-motor 3D stand controller → gym action in [-1, 1]."""

    def __init__(
        self,
        stand_ctrl: np.ndarray | None = None,
        stand_g_palm: np.ndarray | None = None,
        gains: Stand3DGains | None = None,
        use_jacobian: bool = True,
    ):
        self.stand_ctrl = np.asarray(
            SPATIAL_STAND_CTRL if stand_ctrl is None else stand_ctrl, dtype=np.float64
        ).copy()
        self.stand_g_palm = np.asarray(
            SPATIAL_STAND_G_PALM if stand_g_palm is None else stand_g_palm, dtype=np.float64
        ).copy()
        self.gains = gains or Stand3DGains()
        self.use_jacobian = use_jacobian
        self.env = None
        self._com_rel_filt = np.zeros(2)
        self.nominal_action = ctrl_to_action(self.stand_ctrl)

    def set_env(self, env) -> None:
        """Attach an unwrapped ``ThingHandWalkEnv`` for Jacobians / CoM / tips."""
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env

    def reset(self) -> None:
        self._com_rel_filt[:] = 0.0

    def _lean_deltas(self, obs: np.ndarray) -> np.ndarray:
        g = np.asarray(obs[_G_PALM], dtype=np.float64)
        w = np.asarray(obs[_GYRO], dtype=np.float64)
        lean = g - self.stand_g_palm
        ga = self.gains
        pitch = lean[0] + ga.k_gyro_pitch * w[1]
        roll = lean[1] + ga.k_gyro_roll * w[0]

        # Extra roll authority from absolute roll (0 at the pitched stand) + gyro.
        pitch_ang = None
        if obs.shape[0] >= _CORE + 2:
            roll_ang = float(obs[_ROLL_PITCH][0])
            pitch_ang = float(obs[_ROLL_PITCH][1])
            roll += ga.kp_roll * roll_ang + ga.kd_roll * w[0]
            pitch += ga.kd_pitch * w[1]
        elif self.env is not None:
            roll_ang, pitch_ang = self.env._roll_pitch()
            roll += ga.kp_roll * float(roll_ang) + ga.kd_roll * w[0]
            pitch += ga.kd_pitch * w[1]
            pitch_ang = float(pitch_ang)

        d = np.zeros(N_ACT, dtype=np.float64)
        n_f = int(getattr(self.env, "n_fingers", 3)) if self.env is not None else 3
        finger_joints = ((1, 2), (4, 5), (7, 8))[:n_f]
        abds = (0, 3, 6)[:n_f]
        for mcp, pip in finger_joints:
            d[mcp] += ga.k_pitch_mcp * pitch
            d[pip] -= ga.k_pitch_pip * pitch
        for abd in abds:
            d[abd] += ga.k_roll_abd * roll
        d[1] -= ga.k_roll_mcp * roll
        d[4] += 0.5 * ga.k_roll_mcp * roll
        if n_f >= 3:
            d[7] += 0.5 * ga.k_roll_mcp * roll
        else:
            d[4] += 0.5 * ga.k_roll_mcp * roll  # 2F: middle takes ring's roll share

        # Direct pitch hold (replaces the removed root_pitch joint limit).
        if pitch_ang is not None:
            u = ga.kp_pitch_hold * (pitch_ang - ga.pitch_ref) + ga.kd_pitch_hold * w[1]
            for mcp, pip in finger_joints:
                d[mcp] += 0.9 * u
                d[pip] -= 0.45 * u

        # Yaw: differential abduction when root_yaw (or free yaw) is free.
        if self.env is not None and getattr(self.env, "root_yaw_adr", None) is not None:
            yaw = float(self.env.data.qpos[self.env.root_yaw_adr])
            yaw_rate = float(w[2])
            yaw_cmd = ga.kp_yaw_abd * yaw + ga.kd_yaw * yaw_rate
            d[0] -= yaw_cmd
            if n_f >= 3:
                d[6] += yaw_cmd  # ring on the pinky side
            else:
                d[3] += yaw_cmd  # 2F: middle abd
        return d

    def _com_and_stance_deltas(self, obs: np.ndarray) -> np.ndarray:
        ga = self.gains
        d = np.zeros(N_ACT, dtype=np.float64)
        if self.env is None and obs.shape[0] < _CORE + 4:
            return d

        if self.env is not None:
            com_rel = self.env._com_in_support()
            tips = self.env._tip_positions()
            touch = self.env._touch()
        else:
            com_rel = np.asarray(obs[_COM_REL], dtype=np.float64)
            tips = None
            touch = np.asarray(obs[_CONTACT], dtype=np.float64)

        # Simple low-pass for CoM velocity estimate.
        com_vel = (com_rel - self._com_rel_filt) / max(getattr(self.env, "dt", 0.02), 1e-3)
        self._com_rel_filt = 0.8 * self._com_rel_filt + 0.2 * com_rel

        task = np.zeros(3)
        task[0] = ga.k_com_x * com_rel[0] + ga.k_com_xd * com_vel[0]
        task[1] = ga.k_com_y * com_rel[1] + ga.k_com_yd * com_vel[1]

        mode = getattr(self.env, "base_mode", "planar") if self.env is not None else "planar"
        use_jac = self.use_jacobian and self.env is not None and mode in ga.jacobian_modes
        if use_jac:
            J = self.env.tip_jacobians()  # (n_tips, 3, n_act)
            J_avg = J.mean(axis=0)
            J_xy = J_avg[:2, :]
            task_xy = task[:2]
            A = J_xy @ J_xy.T + ga.jac_damping * np.eye(2)
            dq = J_xy.T @ np.linalg.solve(A, task_xy)
            d += dq

            if tips is not None and tips.shape[0] >= 2:
                width = float(tips[0, 1] - tips[-1, 1])
                width_err = ga.target_stance_width - abs(width)
                Jy = J[:, 1, :]
                n_t = Jy.shape[0]
                tip_y_task = np.zeros(n_t)
                tip_y_task[0] = 0.5 * ga.k_stance * width_err
                tip_y_task[-1] = -0.5 * ga.k_stance * width_err
                W = np.ones(N_ACT)
                W[0] = W[3] = W[6] = 3.0
                JW = Jy * W
                A2 = JW @ JW.T + ga.jac_damping * np.eye(n_t)
                dq_w = W * (JW.T @ np.linalg.solve(A2, tip_y_task))
                d += dq_w
        else:
            n_f = int(getattr(self.env, "n_fingers", 3)) if self.env is not None else 3
            for mcp in (1, 4, 7)[:n_f]:
                d[mcp] += 0.05 * ga.k_com_x * com_rel[0]
            d[0] += 0.08 * ga.k_com_y * com_rel[1]
            if n_f >= 3:
                d[6] -= 0.08 * ga.k_com_y * com_rel[1]
            else:
                d[3] -= 0.08 * ga.k_com_y * com_rel[1]

        # Soft contact equalization across active tips (off by default).
        if ga.k_contact_mcp and touch is not None and float(np.sum(touch)) > 1e-3:
            n_f = int(getattr(self.env, "n_fingers", 3)) if self.env is not None else 3
            active = touch[:n_f]
            mean_t = float(np.mean(active))
            for i, mcp in enumerate((1, 4, 7)[:n_f]):
                d[mcp] += ga.k_contact_mcp * (mean_t - float(active[i])) / (mean_t + 1e-6)
        return d

    def _height_deltas(self, obs: np.ndarray) -> np.ndarray:
        d = np.zeros(N_ACT, dtype=np.float64)
        if self.env is None:
            h = float(obs[_HEIGHT]) if obs.shape[0] > _HEIGHT else self.gains.target_height
        else:
            h = float(self.env._palm_height())
        err = self.gains.target_height - h
        # Only push when too low. Pulling down when slightly high collapses into a
        # palm-on-floor crouch on unlocked bases.
        if err <= 0.0:
            return d
        n_f = int(getattr(self.env, "n_fingers", 3)) if self.env is not None else 3
        for mcp, pip in ((1, 2), (4, 5), (7, 8))[:n_f]:
            d[mcp] -= self.gains.k_height_mcp * err
            d[pip] -= self.gains.k_height_pip * err
        return d

    def deltas(self, obs: np.ndarray) -> np.ndarray:
        d = self._lean_deltas(obs) + self._com_and_stance_deltas(obs) + self._height_deltas(obs)
        return np.clip(d, -self.gains.max_delta, self.gains.max_delta)

    def ctrl(self, obs: np.ndarray) -> np.ndarray:
        return np.clip(self.stand_ctrl + self.deltas(obs), CTRL_LO, CTRL_HI)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return ctrl_to_action(self.ctrl(obs)).astype(np.float64)


class ResidualPolicyWrapper:
    """``action = clip(baseline(obs) + residual)`` for residual RL."""

    def __init__(self, baseline: Stand3DController, residual_scale: float = 0.25):
        self.baseline = baseline
        self.residual_scale = residual_scale

    def combine(self, obs: np.ndarray, residual: np.ndarray) -> np.ndarray:
        base = self.baseline(obs)
        return np.clip(base + self.residual_scale * np.asarray(residual, dtype=np.float64), -1.0, 1.0)
