"""2D (planar / locked) elevated IK walk — index/middle alternating."""
from __future__ import annotations

import mujoco
import numpy as np

from walking_hand.baseline.finger_ik import FINGERS, FingerIK
from walking_hand.baseline.stand2d import (
    CTRL_HI,
    CTRL_LO,
    STAND_CTRL,
    Stand2DController,
    ctrl_to_action,
)


def _smooth01(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * (3.0 - 2.0 * s)


def _leg_phase(phi: float, duty: float) -> tuple[str, float]:
    phi = phi % (2.0 * np.pi)
    swing = (1.0 - duty) * 2.0 * np.pi
    if phi < swing:
        return "swing", phi / max(swing, 1e-9)
    return "stance", (phi - swing) / max(2.0 * np.pi - swing, 1e-9)


class Walk2DController:
    """2D (planar / locked) elevated IK walk — index/middle alternating."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        dt: float,
        frequency: float = 0.22,
        step_length: float = 0.014,
        step_height: float = 0.012,
        duty: float = 0.72,
        max_joint_delta: float = 0.35,
        min_palm_height: float = 0.075,
        balance_scale: float = 0.35,
        balance: Stand2DController | None = None,
    ):
        self.model = model
        self.data = data
        self.dt = float(dt)
        self.omega = 2.0 * np.pi * frequency
        self.step_length = step_length
        self.step_height = step_height
        self.duty = duty
        self.max_joint_delta = max_joint_delta
        self.min_palm_height = min_palm_height
        self.balance_scale = balance_scale
        self.balance = balance or Stand2DController()
        self.stand_ctrl = STAND_CTRL.copy()
        self.phase = 0.0
        self.ik = FingerIK(model, data)
        self.palm_id = model.body("palm").id
        self.tip_palm0 = {f: None for f in FINGERS}
        self._initialized = False
        self._env_ref = None

    def reset(self):
        mujoco.mj_forward(self.model, self.data)
        R = self.data.xmat[self.palm_id].reshape(3, 3)
        p = self.data.xpos[self.palm_id]
        for f in FINGERS:
            tip = self.ik.tip_world(f)
            self.tip_palm0[f] = R.T @ (tip - p)
        self.phase = 0.0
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

    def _height_from_obs(self, obs: np.ndarray) -> float:
        if hasattr(self.balance, "env") and self.balance.env is not None:
            return float(self.balance.env._palm_height())
        n = len(self.stand_ctrl)
        return float(obs[2 * n + 9]) if obs.shape[0] > 2 * n + 9 else 0.1

    def _hold_stand(self, obs: np.ndarray) -> np.ndarray:
        q = np.clip(self.stand_ctrl + self.balance.deltas(obs), CTRL_LO, CTRL_HI)
        return ctrl_to_action(q).astype(np.float64)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if not self._initialized:
            self.reset()
        if self._height_from_obs(obs) < self.min_palm_height:
            self.phase += 0.15 * self.omega * self.dt
            return self._hold_stand(obs)

        R = self.data.xmat[self.palm_id].reshape(3, 3)
        p = self.data.xpos[self.palm_id]
        # Walk along world +x, expressed in the palm frame.
        ex = R.T @ np.array([1.0, 0.0, 0.0])
        L, H = self.step_length, self.step_height
        n = len(self.stand_ctrl)
        targets: dict[str, np.ndarray] = {}
        mask = np.ones(n, dtype=np.float64)
        # Classic two-finger alternating gait (ring stays on stand_ctrl).
        for f, offset, sl in (
            ("index", 0.0, slice(0, 3)),
            ("middle", np.pi, slice(3, 6)),
        ):
            mode, s = _leg_phase(self.phase + offset, self.duty)
            u = _smooth01(s)
            t0 = self.tip_palm0[f]
            if mode == "swing":
                tip_p = t0 - 0.5 * L * ex + L * u * ex
                tip_p = tip_p + np.array([0.0, 0.0, H * np.sin(np.pi * u)])
                mask[sl] = 0.2
            else:
                tip_p = t0 + 0.5 * L * ex - L * u * ex
                tip_p = tip_p.copy()
                tip_p[2] = t0[2]
            targets[f] = p + R @ tip_p

        q_ik = self.ik.solve(targets, q_seed=np.asarray(obs[0:n], dtype=np.float64))
        if n >= 9:
            q_ik[6:9] = self.stand_ctrl[6:9]
        dq = np.clip(q_ik - self.stand_ctrl, -self.max_joint_delta, self.max_joint_delta)
        q = np.clip(
            self.stand_ctrl + dq + self.balance_scale * self.balance.deltas(obs) * mask,
            CTRL_LO,
            CTRL_HI,
        )
        self.phase += self.omega * self.dt
        return ctrl_to_action(q).astype(np.float64)
