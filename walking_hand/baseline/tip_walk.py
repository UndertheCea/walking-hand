"""Clocked tip-IK walk (planar 2F + spatial 3F), open-loop and closed-loop.

OL/CL × 2D/3D: ``OpenLoopTipWalk2D``, ``ClosedLoopTipWalk2D``,
``OpenLoopTipWalk3D``, ``ClosedLoopTipWalk3D``.

Phase clock → swing/stance tip targets → finger IK. CL adds lean PD + recover.
Force-MPC tripod lives in ``walk3d.Walk3DController`` (used by height_force).
"""
from __future__ import annotations

import mujoco
import numpy as np

from walking_hand.baseline.finger_ik import FingerIK
from walking_hand.baseline.gait_core import (
    MARCH_BALANCE_SCALE,
    MARCH_DUTY,
    MARCH_FREQUENCY,
    MARCH_MAX_JOINT_DELTA,
    MARCH_PITCH_REF,
    MARCH_PITCH_TOL,
    MARCH_RECOVER_STEPS,
    MARCH_SETTLE_STEPS,
    MARCH_STEP_HEIGHT,
    MARCH_STEP_LENGTH,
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


class _BaseTipWalk2D:
    """Shared phase clock + tip IK march/walk for planar 2F."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        dt: float,
        *,
        closed_loop: bool,
        frequency: float = MARCH_FREQUENCY,
        step_length: float = MARCH_STEP_LENGTH,
        step_height: float = MARCH_STEP_HEIGHT,
        duty: float = MARCH_DUTY,
        max_joint_delta: float = MARCH_MAX_JOINT_DELTA,
        settle_steps: int = MARCH_SETTLE_STEPS,
        balance_scale: float = MARCH_BALANCE_SCALE,
        recover_steps: int = MARCH_RECOVER_STEPS,
        pitch_tol: float = MARCH_PITCH_TOL,
        pitch_ref: float = MARCH_PITCH_REF,
        swing_fingers: tuple[str, ...] = ("index", "middle"),
        balance: Stand2DController | None = None,
    ):
        self.model = model
        self.data = data
        self.dt = float(dt)
        self.closed_loop = bool(closed_loop)
        self.omega = 2.0 * np.pi * frequency
        self.step_length = float(step_length)
        self.step_height = float(step_height)
        self.duty = float(duty)
        self.max_joint_delta = float(max_joint_delta)
        self.settle_steps = int(settle_steps)
        self.balance_scale = float(balance_scale) if closed_loop else 0.0
        self.recover_steps = int(recover_steps) if closed_loop else 0
        self.pitch_tol = float(pitch_tol)
        self.pitch_ref = float(pitch_ref)
        self.swing_fingers = tuple(swing_fingers)
        self.balance = balance or Stand2DController()
        self.stand_ctrl = STAND_CTRL.copy()
        self.phase = 0.0
        self._step_i = 0
        self._recover = 0
        self.ik = FingerIK(model, data)
        self.palm_id = model.body("palm").id
        self.tip_palm0: dict[str, np.ndarray] = {}
        self._initialized = False
        self._env_ref = None

    def reset(self):
        mujoco.mj_forward(self.model, self.data)
        self.tip_palm0 = capture_tip_palm0(self.ik, self.palm_id, self.data)
        self.phase = 0.0
        self._step_i = 0
        self._recover = 0
        self._initialized = True
        if hasattr(self.balance, "reset"):
            self.balance.reset()

    def set_env(self, env) -> None:
        raw = env.unwrapped if hasattr(env, "unwrapped") else env
        self._env_ref = raw
        if hasattr(self.balance, "set_env"):
            self.balance.set_env(raw)
        else:
            self.balance.env = raw

    def _env(self):
        if self._env_ref is not None:
            return self._env_ref
        return getattr(self.balance, "env", None)

    def _pitch(self) -> float:
        env = self._env()
        if env is None or getattr(env, "root_pitch_adr", None) is None:
            return self.pitch_ref
        return float(env.data.qpos[env.root_pitch_adr])

    def _palm_dragging(self) -> bool:
        env = self._env()
        if env is None or not hasattr(env, "_palm_dragging"):
            return False
        return bool(env._palm_dragging())

    def _hold_stand(self, obs: np.ndarray) -> np.ndarray:
        bal = self.balance_scale * self.balance.deltas(obs) if self.closed_loop else 0.0
        q = np.clip(self.stand_ctrl + bal, CTRL_LO, CTRL_HI)
        return ctrl_to_action(q).astype(np.float64)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if not self._initialized:
            self.reset()
        self._step_i += 1

        # Only arm recover when idle; re-arming every step while out of band
        # never lets the countdown finish (pitch settle ≠ keyframe after limit removal).
        if self.closed_loop and self._recover == 0:
            if abs(self._pitch() - self.pitch_ref) > self.pitch_tol or self._palm_dragging():
                self._recover = self.recover_steps

        if self._step_i < self.settle_steps or self._recover > 0:
            if self._recover > 0:
                self._recover -= 1
            return self._hold_stand(obs)

        R = self.data.xmat[self.palm_id].reshape(3, 3)
        p = self.data.xpos[self.palm_id]
        n = len(self.stand_ctrl)
        targets, swing = march_tip_targets(
            phase=self.phase,
            duty=self.duty,
            step_length=self.step_length,
            step_height=self.step_height,
            tip_palm0=self.tip_palm0,
            palm_pos=p,
            palm_R=R,
            swing_fingers=self.swing_fingers,
        )
        q = self.stand_ctrl.copy()
        if targets is not None:
            q = ik_clamp_to_stand(
                self.ik,
                targets,
                self.stand_ctrl,
                np.asarray(obs[0:n], dtype=np.float64),
                swing,
                self.max_joint_delta,
                lock_fingers=("ring",),
            )
        if self.closed_loop and self.balance_scale != 0.0:
            q = np.clip(q + self.balance_scale * self.balance.deltas(obs), CTRL_LO, CTRL_HI)
        # Keep curled ring on stand (2F planar).
        q[6:9] = self.stand_ctrl[6:9]
        self.phase += self.omega * self.dt
        return ctrl_to_action(q).astype(np.float64)


class OpenLoopTipWalk2D(_BaseTipWalk2D):
    """Planar open-loop tip-IK: phase clock + tip IK, no lean/recover."""

    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        super().__init__(model, data, dt, closed_loop=False, **kwargs)


class ClosedLoopTipWalk2D(_BaseTipWalk2D):
    """Planar closed-loop tip-IK: same gait + lean PD + pitch/palm recover."""

    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        super().__init__(model, data, dt, closed_loop=True, **kwargs)


class _BaseTipWalk3D:
    """Shared spatial tip-IK march (ring planted). OL vs CL differ only in feedback."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        dt: float,
        *,
        closed_loop: bool,
        frequency: float = MARCH_FREQUENCY,
        step_length: float = MARCH_STEP_LENGTH,
        step_height: float = MARCH_STEP_HEIGHT,
        duty: float = MARCH_DUTY,
        max_joint_delta: float = MARCH_MAX_JOINT_DELTA,
        settle_steps: int = MARCH_SETTLE_STEPS,
        balance_scale: float = MARCH_BALANCE_SCALE,
        tip_x_plant: float = 0.0,
        recover_steps: int = MARCH_RECOVER_STEPS,
        pitch_tol: float = MARCH_PITCH_TOL,
        pitch_ref: float = MARCH_PITCH_REF,
        swing_fingers: tuple[str, ...] = ("index", "middle"),
        balance: Stand3DController | None = None,
    ):
        self.model = model
        self.data = data
        self.dt = float(dt)
        self.closed_loop = bool(closed_loop)
        self.omega = 2.0 * np.pi * frequency
        self.step_length = float(step_length)
        self.step_height = float(step_height)
        self.duty = float(duty)
        self.max_joint_delta = float(max_joint_delta)
        self.settle_steps = int(settle_steps)
        self.balance_scale = float(balance_scale) if closed_loop else 0.0
        self.tip_x_plant = float(tip_x_plant)
        self.recover_steps = int(recover_steps) if closed_loop else 0
        self.pitch_tol = float(pitch_tol)
        self.pitch_ref = float(pitch_ref)
        self.swing_fingers = tuple(swing_fingers)
        self.balance = balance or Stand3DController()
        self.stand_ctrl = SPATIAL_STAND_CTRL.copy()
        self.phase = 0.0
        self._step_i = 0
        self._recover = 0
        self.ik = FingerIK(model, data)
        self.palm_id = model.body("palm").id
        self.tip_palm0: dict[str, np.ndarray] = {}
        self._initialized = False
        self._env_ref = None

    def reset(self):
        mujoco.mj_forward(self.model, self.data)
        self.tip_palm0 = capture_tip_palm0(self.ik, self.palm_id, self.data)
        self.phase = 0.0
        self._step_i = 0
        self._recover = 0
        self._initialized = True
        if hasattr(self.balance, "reset"):
            self.balance.reset()

    def set_env(self, env) -> None:
        raw = env.unwrapped if hasattr(env, "unwrapped") else env
        self._env_ref = raw
        if hasattr(self.balance, "set_env"):
            self.balance.set_env(raw)

    def _env(self):
        if self._env_ref is not None:
            return self._env_ref
        return getattr(self.balance, "env", None)

    def _pitch(self) -> float:
        env = self._env()
        if env is None or getattr(env, "root_pitch_adr", None) is None:
            return self.pitch_ref
        return float(env.data.qpos[env.root_pitch_adr])

    def _palm_dragging(self) -> bool:
        env = self._env()
        if env is None or not hasattr(env, "_palm_dragging"):
            return False
        return bool(env._palm_dragging())

    def _hold_stand(self, obs: np.ndarray) -> np.ndarray:
        bal = self.balance_scale * self.balance.deltas(obs) if self.closed_loop else 0.0
        q = np.clip(self.stand_ctrl + bal, CTRL_LO, CTRL_HI)
        return ctrl_to_action(q).astype(np.float64)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if not self._initialized:
            self.reset()
        self._step_i += 1

        if self.closed_loop:
            if self._recover == 0 and (
                abs(self._pitch() - self.pitch_ref) > self.pitch_tol or self._palm_dragging()
            ):
                self._recover = self.recover_steps

        if self._step_i < self.settle_steps or self._recover > 0:
            if self._recover > 0:
                self._recover -= 1
            return self._hold_stand(obs)

        R = self.data.xmat[self.palm_id].reshape(3, 3)
        p = self.data.xpos[self.palm_id]
        n = len(self.stand_ctrl)
        targets, swing = march_tip_targets(
            phase=self.phase,
            duty=self.duty,
            step_length=self.step_length,
            step_height=self.step_height,
            tip_palm0=self.tip_palm0,
            palm_pos=p,
            palm_R=R,
            swing_fingers=self.swing_fingers,
            plant_fingers=("ring",),
            tip_x_plant=self.tip_x_plant,
        )
        q = self.stand_ctrl.copy()
        if targets is not None:
            q = ik_clamp_to_stand(
                self.ik,
                targets,
                self.stand_ctrl,
                np.asarray(obs[0:n], dtype=np.float64),
                swing,
                self.max_joint_delta,
            )
        if self.closed_loop and self.balance_scale != 0.0:
            q = np.clip(q + self.balance_scale * self.balance.deltas(obs), CTRL_LO, CTRL_HI)
        self.phase += self.omega * self.dt
        return ctrl_to_action(q).astype(np.float64)


class OpenLoopTipWalk3D(_BaseTipWalk3D):
    """Spatial open-loop tip-IK: phase + tip IK, ring planted, no lean/recover."""

    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        super().__init__(model, data, dt, closed_loop=False, **kwargs)


class ClosedLoopTipWalk3D(_BaseTipWalk3D):
    """Spatial closed-loop tip-IK: same gait + lean PD + pitch/palm recover (default)."""

    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        super().__init__(model, data, dt, closed_loop=True, **kwargs)

# Optional short names (diagnose / old scripts).
TipWalk2DController = ClosedLoopTipWalk2D
TipWalk3DController = ClosedLoopTipWalk3D
