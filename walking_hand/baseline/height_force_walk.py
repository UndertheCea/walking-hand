"""Planar force-MPC / tip-IK walk with palm-height prioritized gains.

``HeightForceWalk2D`` wraps tip-IK with a GRF→Δq height/vx correction.
"""
from __future__ import annotations

import numpy as np

from walking_hand.baseline.force_mpc import (
    ForceMPCGains,
    allocate_grfs,
    desired_com_wrench,
    grfs_to_joint_delta,
)
from walking_hand.baseline.gait_core import (
    GAIT_PITCH_REF,
    GAIT_RECOVER_STEPS,
    GAIT_SETTLE_STEPS,
)
from walking_hand.baseline.stand2d import (
    CTRL_HI,
    CTRL_LO,
    STAND_CTRL,
    Stand2DController,
    ctrl_to_action,
)
from walking_hand.baseline.tip_walk import ClosedLoopTipWalk2D, OpenLoopTipWalk2D


def height_force_gains() -> ForceMPCGains:
    return ForceMPCGains(
        vx_des=0.018,
        kp_vx=2.0,
        kp_vz=55.0,
        z_des=0.103,
        az_max=1.4,
        kp_pitch=0.70,
        kd_pitch=0.12,
        force_scale=0.22,
        max_dq=0.035,
        pitch_ref=GAIT_PITCH_REF,
    )


class HeightForceWalk2D:
    """Planar force-inspired walk: tip IK gait + GRF→Δq height/vx correction."""

    def __init__(self, model, data, dt, *, closed_loop: bool = True, **kwargs):
        self.closed_loop = closed_loop
        # Expose the previous fixed blend and IK limit for baseline-only tuning.
        self.force_blend = float(kwargs.get("force_blend", 0.3))
        if not 0.0 <= self.force_blend <= 1.0:
            raise ValueError("force_blend must be in [0, 1]")
        bal = Stand2DController()
        self.base = (ClosedLoopTipWalk2D if closed_loop else OpenLoopTipWalk2D)(
            model,
            data,
            dt,
            frequency=kwargs.get("frequency", 0.18),
            step_length=kwargs.get("step_length", 0.018),
            step_height=kwargs.get("step_height", 0.004),
            duty=kwargs.get("duty", 0.92),
            settle_steps=kwargs.get("settle_steps", GAIT_SETTLE_STEPS),
            balance_scale=kwargs.get("balance_scale", 0.06),
            recover_steps=kwargs.get("recover_steps", GAIT_RECOVER_STEPS),
            balance=bal,
            max_joint_delta=kwargs.get("max_joint_delta", 0.06),
            pitch_tol=kwargs.get("pitch_tol", 0.10),
            pitch_ref=kwargs.get("pitch_ref", 0.7815),
        )
        self.gains = height_force_gains()
        self.gains.vx_des = 0.05
        self._env_ref = None

    def set_env(self, env):
        raw = env.unwrapped if hasattr(env, "unwrapped") else env
        self._env_ref = raw
        self.base.set_env(raw)

    def reset(self):
        self.base.reset()

    def __call__(self, obs):
        a = self.base(obs)
        env = self._env_ref
        if env is None:
            return a
        contact = env._contact_flags(0.05) > 0.5
        n = min(int(env.n_fingers), 2)
        stance = np.zeros(env.n_tips, dtype=bool)
        stance[:n] = contact[:n]
        if not np.any(stance):
            return a
        mass = float(env.model.body_subtreemass[env.base_id])
        com = env._subtree_com()
        tips = env._tip_positions()
        com_vel = env._base_linvel_world()
        com_rel = env._com_in_support()
        roll, pitch = env._roll_pitch()
        n_act = 9
        gyro = np.asarray(obs[2 * n_act + 3 : 2 * n_act + 6], dtype=np.float64)
        F, tau = desired_com_wrench(
            mass=mass,
            com_vel=com_vel,
            com_rel=com_rel,
            palm_height=float(env._palm_height()),
            roll=float(roll),
            pitch=float(pitch),
            yaw=0.0,
            gyro_palm=gyro,
            gains=self.gains,
        )
        grfs = allocate_grfs(tips, com, stance, F, tau, self.gains)
        dq = grfs_to_joint_delta(env.tip_jacobians(), grfs, self.gains)
        # Map Δq through action space locally around current action.
        q = STAND_CTRL.copy()
        q[: len(dq)] = np.clip(
            np.asarray(obs[0 : len(dq)], dtype=np.float64) + dq,
            CTRL_LO[: len(dq)],
            CTRL_HI[: len(dq)],
        )
        a_f = ctrl_to_action(q)
        return np.clip((1.0 - self.force_blend) * a + self.force_blend * a_f, -1.0, 1.0).astype(np.float64)
