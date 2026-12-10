"""Least-squares whole-body tip + CoM velocity tracking (simple WBC).

OL/CL × 2D/3D: ``OpenLoopWBCWalk2D``, ``ClosedLoopWBCWalk2D``,
``OpenLoopWBCWalk3D``, ``ClosedLoopWBCWalk3D``.
"""
from __future__ import annotations

import mujoco
import numpy as np

from walking_hand.baseline.finger_ik import FINGERS, FingerIK
from walking_hand.baseline.gait_core import (
    GAIT_PITCH_REF,
    GAIT_PITCH_TOL,
    GAIT_RECOVER_STEPS,
    GAIT_SETTLE_STEPS,
    capture_tip_palm0,
    ik_clamp_to_stand,
    march_tip_targets,
)
from walking_hand.baseline.stand2d import (
    CTRL_HI,
    CTRL_LO,
    STAND_CTRL,
    Stand2DController,
    ctrl_to_action,
)
from walking_hand.baseline.stand3d import SPATIAL_STAND_CTRL, Stand3DController


class _BaseWBCWalk:
    """Least-squares tip + CoM velocity tracking (simple WBC)."""

    def __init__(
        self,
        model,
        data,
        dt,
        *,
        planar: bool,
        closed_loop: bool,
        vx_des: float = 0.06,
        h_des: float = 0.103,
        step_length: float = 0.035,
        step_height: float = 0.008,
        frequency: float = 0.25,
        duty: float = 0.85,
        settle_steps: int = GAIT_SETTLE_STEPS,
        recover_steps: int = GAIT_RECOVER_STEPS,
        pitch_tol: float = GAIT_PITCH_TOL,
        pitch_ref: float = GAIT_PITCH_REF,
        w_com: float = 2.0,
        w_tip: float = 1.0,
        w_reg: float = 1e-3,
        dq_scale: float = 0.55,
        max_dq: float = 0.12,
        balance_scale: float = 0.06,
        posture_blend: float = 0.0,
        ik_blend: float = 0.35,
        com_jacobian_sign: float = 1.0,
    ):
        self.model, self.data, self.dt = model, data, float(dt)
        self.planar, self.closed_loop = planar, closed_loop
        self.vx_des, self.h_des = float(vx_des), float(h_des)
        self.step_length, self.step_height = float(step_length), float(step_height)
        self.omega = 2.0 * np.pi * frequency
        self.duty = float(duty)
        self.settle_steps = int(settle_steps)
        self.recover_steps = int(recover_steps) if closed_loop else 0
        self.pitch_tol, self.pitch_ref = float(pitch_tol), float(pitch_ref)
        self.w_com, self.w_tip, self.w_reg = float(w_com), float(w_tip), float(w_reg)
        self.posture_blend = float(posture_blend)
        if not 0.0 <= self.posture_blend <= 1.0:
            raise ValueError("posture_blend must be in [0, 1]")
        self.ik_blend = float(ik_blend)
        self.com_jacobian_sign = float(com_jacobian_sign)
        if not 0.0 <= self.ik_blend <= 1.0:
            raise ValueError("ik_blend must be in [0, 1]")
        if self.com_jacobian_sign not in (-1.0, 1.0):
            raise ValueError("com_jacobian_sign must be -1 or +1")
        self.dq_scale, self.max_dq = float(dq_scale), float(max_dq)
        self.balance_scale = float(balance_scale) if closed_loop else 0.0
        self.swing_fingers = ("index", "middle")
        self.plant_fingers = () if planar else ("ring",)
        self.lock_fingers = ("ring",) if planar else ()
        self.balance = Stand2DController() if planar else Stand3DController()
        self.stand_ctrl = (STAND_CTRL if planar else SPATIAL_STAND_CTRL).copy()
        self.ik = FingerIK(model, data)
        self.palm_id = model.body("palm").id
        self._env_ref = None
        self.phase = 0.0
        self._step_i = 0
        self._recover = 0
        self.tip_palm0 = {}
        self._initialized = False

    def set_env(self, env):
        raw = env.unwrapped if hasattr(env, "unwrapped") else env
        self._env_ref = raw
        if hasattr(self.balance, "set_env"):
            self.balance.set_env(raw)

    def _env(self):
        return self._env_ref

    def reset(self):
        mujoco.mj_forward(self.model, self.data)
        self.tip_palm0 = capture_tip_palm0(self.ik, self.palm_id, self.data)
        self.phase = 0.0
        self._step_i = 0
        self._recover = 0
        self._initialized = True
        if hasattr(self.balance, "reset"):
            self.balance.reset()

    def _pitch(self):
        env = self._env()
        if env is None or getattr(env, "root_pitch_adr", None) is None:
            return self.pitch_ref
        return float(env.data.qpos[env.root_pitch_adr])

    def _hold(self, obs):
        bal = self.balance_scale * self.balance.deltas(obs) if self.closed_loop else 0.0
        return ctrl_to_action(np.clip(self.stand_ctrl + bal, CTRL_LO, CTRL_HI))

    def __call__(self, obs):
        if not self._initialized:
            self.reset()
        self._step_i += 1
        env = self._env()
        if self.closed_loop and env is not None and self._recover == 0:
            drag = hasattr(env, "_palm_dragging") and env._palm_dragging()
            if abs(self._pitch() - self.pitch_ref) > self.pitch_tol or drag:
                self._recover = self.recover_steps
        if self._recover > 0:
            self._recover -= 1
            return self._hold(obs)
        if self._step_i < self.settle_steps:
            return self._hold(obs)
        if env is None:
            return self._hold(obs)

        R = self.data.xmat[self.palm_id].reshape(3, 3)
        p = self.data.xpos[self.palm_id]
        targets, swing = march_tip_targets(
            phase=self.phase,
            duty=self.duty,
            step_length=self.step_length,
            step_height=self.step_height,
            tip_palm0=self.tip_palm0,
            palm_pos=p,
            palm_R=R,
            swing_fingers=self.swing_fingers,
            plant_fingers=self.plant_fingers,
        )
        n = len(self.stand_ctrl)
        q = self.stand_ctrl.copy()
        if targets is not None:
            q = ik_clamp_to_stand(
                self.ik,
                targets,
                self.stand_ctrl,
                np.asarray(obs[0:n], dtype=np.float64),
                swing,
                self.max_dq,
                lock_fingers=self.lock_fingers,
            )

        # WBC velocity correction on actuated joints.
        J = env.tip_jacobians()  # (n_tips, 3, n_act)
        n_act = J.shape[2]
        vx = float(env._base_linvel_world()[0])
        h = float(env._palm_height())
        v_com = np.array([self.vx_des - vx, 0.0, 1.8 * (self.h_des - h)], dtype=np.float64)
        # Approximate CoM Jacobian as mean of tip Jacobians (coarse but stable).
        # -1 tests the support kinematics v_base ~= -J_tip qdot.
        # +1 preserves the legacy coarse approximation by default.
        J_com = self.com_jacobian_sign * J.mean(axis=0)  # (3, n_act)
        A_rows = [np.sqrt(self.w_com) * J_com]
        b_rows = [np.sqrt(self.w_com) * v_com]
        names = list(FINGERS)[: J.shape[0]]
        for i, f in enumerate(names):
            tip = self.ik.tip_world(f)
            if targets is not None and f in targets:
                v_des = 25.0 * (targets[f] - tip)  # P-task as velocity
            else:
                v_des = np.zeros(3)
            A_rows.append(np.sqrt(self.w_tip) * J[i])
            b_rows.append(np.sqrt(self.w_tip) * v_des)
        A = np.vstack(A_rows)
        b = np.concatenate(b_rows)
        H = A.T @ A + self.w_reg * np.eye(n_act)
        try:
            dq = np.linalg.solve(H, A.T @ b)
        except np.linalg.LinAlgError:
            dq = np.linalg.lstsq(H, A.T @ b, rcond=None)[0]
        dq = np.clip(self.dq_scale * dq, -self.max_dq, self.max_dq)
        q_now = np.asarray(obs[0:n_act], dtype=np.float64)
        q[:n_act] = np.clip(q_now + dq, CTRL_LO[:n_act], CTRL_HI[:n_act])
        # Blend with IK posture for swing clarity.
        if targets is not None:
            q = (1.0 - self.ik_blend) * q + self.ik_blend * ik_clamp_to_stand(
                self.ik,
                targets,
                self.stand_ctrl,
                q_now,
                swing,
                self.max_dq,
                lock_fingers=self.lock_fingers,
            )
        if targets is None and self.posture_blend:
            # Optional posture prior during double stance prevents qdot drift.
            q = (1.0 - self.posture_blend) * q + self.posture_blend * self.stand_ctrl
        if self.closed_loop and self.balance_scale:
            q = np.clip(q + self.balance_scale * self.balance.deltas(obs), CTRL_LO, CTRL_HI)
        if self.planar:
            q[6:9] = self.stand_ctrl[6:9]
        self.phase += self.omega * self.dt
        return ctrl_to_action(np.clip(q, CTRL_LO, CTRL_HI)).astype(np.float64)


class OpenLoopWBCWalk2D(_BaseWBCWalk):
    def __init__(self, model, data, dt, **kw):
        kw.pop("closed_loop", None)
        kw.pop("planar", None)
        super().__init__(model, data, dt, planar=True, closed_loop=False, **kw)


class ClosedLoopWBCWalk2D(_BaseWBCWalk):
    def __init__(self, model, data, dt, **kw):
        kw.pop("closed_loop", None)
        kw.pop("planar", None)
        super().__init__(model, data, dt, planar=True, closed_loop=True, **kw)


class OpenLoopWBCWalk3D(_BaseWBCWalk):
    def __init__(self, model, data, dt, **kw):
        kw.pop("closed_loop", None)
        kw.pop("planar", None)
        kw.setdefault("vx_des", 0.03)
        kw.setdefault("step_length", 0.02)
        super().__init__(model, data, dt, planar=False, closed_loop=False, **kw)


class ClosedLoopWBCWalk3D(_BaseWBCWalk):
    def __init__(self, model, data, dt, **kw):
        kw.pop("closed_loop", None)
        kw.pop("planar", None)
        kw.setdefault("vx_des", 0.03)
        kw.setdefault("step_length", 0.02)
        super().__init__(model, data, dt, planar=False, closed_loop=True, **kw)
