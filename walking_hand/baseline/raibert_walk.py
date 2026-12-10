"""Raibert / capture-point foothold walk (third classical baseline).

Distinct from tip-IK (fixed phase, palm-relative tips) and CoM-FSM (fixed +L
foothold after CoM clears support):

- Foothold uses a Raibert/CP rule:
      land_x = com_x + (vx / ω0) + k_v (vx − vx_des) + L_bias
  with ω0 = sqrt(g / h_palm).
- Cadence is time-triggered (short stance); CL adds lean PD + pitch/palm recover
  and a light stance slip/push so the body follows the feet.

2D: index/middle alternate, ring curled.  3D: ring planted; milder push/slip.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from walking_hand.baseline.finger_ik import FINGERS, FingerIK
from walking_hand.baseline.force_mpc import swing_bezier
from walking_hand.baseline.gait_core import (
    GAIT_BALANCE_SCALE,
    GAIT_PITCH_REF,
    GAIT_PITCH_TOL,
    GAIT_RECOVER_STEPS,
    GAIT_SETTLE_STEPS,
    ik_clamp_to_stand,
)
from walking_hand.baseline.stand2d import (
    CTRL_HI,
    CTRL_LO,
    STAND_CTRL,
    Stand2DController,
    ctrl_to_action,
)
from walking_hand.baseline.stand3d import SPATIAL_STAND_CTRL, Stand3DController

G = 9.81
# Shared OL / spatial defaults. Planar CL uses its saved tuned configuration below.
CP_STEP_BIAS = 0.0200
CP_STEP_HEIGHT = 0.010
CP_STANCE_MIN = 12
CP_STANCE_MAX = 32
CP_SWING_STEPS = 20
CP_KV = 0.10
CP_VX_DES = 0.10
CP_BALANCE_SCALE = max(GAIT_BALANCE_SCALE, 0.08)
CP_PUSH_MCP = 0.12
CP_PUSH_PIP = 0.04
CP_STANCE_SLIP = 0.003
CP_MAX_JOINT_DELTA = 0.16
CP_LAND_MIN = 0.015
CP_LAND_MAX = 0.070

# Planar CL defaults: configs/baseline_defaults.json profile cp2d_cl.
def _load_planar_cl_defaults() -> dict:
    path = Path(__file__).resolve().parents[2] / "configs" / "baseline_defaults.json"
    profile = json.loads(path.read_text()).get("profiles", {}).get("cp2d_cl")
    if not profile or not profile.get("params"):
        raise FileNotFoundError(f"missing cp2d_cl params in {path}")
    return dict(profile["params"])


PLANAR_CL_DEFAULTS = _load_planar_cl_defaults()

_MCP = {"index": 1, "middle": 4, "ring": 7}
_PIP = {"index": 2, "middle": 5, "ring": 8}


class _BaseRaibertWalk:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        dt: float,
        *,
        planar: bool,
        closed_loop: bool,
        step_bias: float = CP_STEP_BIAS,
        step_height: float = CP_STEP_HEIGHT,
        stance_min: int = CP_STANCE_MIN,
        stance_max: int = CP_STANCE_MAX,
        swing_steps: int = CP_SWING_STEPS,
        k_v: float = CP_KV,
        vx_des: float = CP_VX_DES,
        max_joint_delta: float = CP_MAX_JOINT_DELTA,
        settle_steps: int = GAIT_SETTLE_STEPS,
        balance_scale: float = CP_BALANCE_SCALE,
        recover_steps: int = GAIT_RECOVER_STEPS,
        pitch_tol: float = GAIT_PITCH_TOL,
        pitch_ref: float = GAIT_PITCH_REF,
        push_mcp: float = CP_PUSH_MCP,
        push_pip: float = CP_PUSH_PIP,
        stance_slip: float = CP_STANCE_SLIP,
        balance=None,
    ):
        self.model = model
        self.data = data
        self.dt = float(dt)
        self.planar = bool(planar)
        self.closed_loop = bool(closed_loop)
        self.step_bias = float(step_bias)
        self.step_height = float(step_height)
        self.stance_min = int(stance_min)
        self.stance_max = int(stance_max)
        self.swing_steps = int(swing_steps)
        self.k_v = float(k_v)
        self.vx_des = float(vx_des)
        self.max_joint_delta = float(max_joint_delta)
        self.settle_steps = int(settle_steps)
        self.balance_scale = float(balance_scale) if closed_loop else 0.0
        self.recover_steps = int(recover_steps) if closed_loop else 0
        self.pitch_tol = float(pitch_tol)
        self.pitch_ref = float(pitch_ref)
        self.push_mcp = float(push_mcp)
        self.push_pip = float(push_pip)
        self.stance_slip = float(stance_slip)

        self.swing_fingers: tuple[str, ...] = ("index", "middle")
        self.plant_fingers: tuple[str, ...] = () if planar else ("ring",)
        self.lock_fingers: tuple[str, ...] = ("ring",) if planar else ()

        if balance is not None:
            self.balance = balance
        elif planar:
            self.balance = Stand2DController()
        else:
            self.balance = Stand3DController()

        self.stand_ctrl = (STAND_CTRL if planar else SPATIAL_STAND_CTRL).copy()
        self.ik = FingerIK(model, data)
        self.palm_id = model.body("palm").id
        self._env_ref = None

        self.state = "settle"
        self._step_i = 0
        self._stance_t = 0
        self._swing_t = 0
        self._recover = 0
        self._swing_i = 0
        self._swing_finger: str | None = None
        self._swing_start: np.ndarray | None = None
        self._swing_land: np.ndarray | None = None
        self.foothold: dict[str, np.ndarray] = {}
        self._initialized = False

    def set_env(self, env) -> None:
        raw = env.unwrapped if hasattr(env, "unwrapped") else env
        self._env_ref = raw
        if hasattr(self.balance, "set_env"):
            self.balance.set_env(raw)

    def _env(self):
        return self._env_ref or getattr(self.balance, "env", None)

    def reset(self):
        mujoco.mj_forward(self.model, self.data)
        self.state = "settle"
        self._step_i = 0
        self._stance_t = 0
        self._swing_t = 0
        self._recover = 0
        self._swing_i = 0
        self._swing_finger = None
        self._swing_start = None
        self._swing_land = None
        self.foothold = {}
        self._initialized = True
        if hasattr(self.balance, "reset"):
            self.balance.reset()

    def _pitch(self) -> float:
        env = self._env()
        if env is None or getattr(env, "root_pitch_adr", None) is None:
            return self.pitch_ref
        return float(env.data.qpos[env.root_pitch_adr])

    def _palm_dragging(self) -> bool:
        env = self._env()
        return bool(env is not None and hasattr(env, "_palm_dragging") and env._palm_dragging())

    def _tip(self, finger: str) -> np.ndarray:
        return self.ik.tip_world(finger)

    def _com(self) -> np.ndarray:
        env = self._env()
        if env is not None:
            return env._subtree_com()
        return self.data.subtree_com[self.palm_id].copy()

    def _vx(self) -> float:
        env = self._env()
        if env is None or not hasattr(env, "_base_linvel_world"):
            return 0.0
        return float(env._base_linvel_world()[0])

    def _palm_h(self) -> float:
        env = self._env()
        if env is not None and hasattr(env, "_palm_height"):
            return max(float(env._palm_height()), 0.05)
        return 0.10

    def _capture_footholds(self) -> None:
        for f in FINGERS:
            tip = self._tip(f).copy()
            tip[2] = 0.0
            self.foothold[f] = tip

    def _hold_stand(self, obs: np.ndarray) -> np.ndarray:
        bal = self.balance_scale * self.balance.deltas(obs) if self.closed_loop else 0.0
        q = np.clip(self.stand_ctrl + bal, CTRL_LO, CTRL_HI)
        return ctrl_to_action(q).astype(np.float64)

    def _next_swing_finger(self) -> str:
        return self.swing_fingers[self._swing_i % len(self.swing_fingers)]

    def _support_fingers(self, swing: str | None) -> list[str]:
        out = [f for f in self.swing_fingers if f != swing]
        out.extend(self.plant_fingers)
        return out

    def _raibert_land_x(self, start_x: float) -> float:
        """Capture-point / Raibert foothold along +x."""
        com = self._com()
        vx = self._vx()
        h = self._palm_h()
        omega0 = float(np.sqrt(G / h))
        # p* ≈ x + vx/ω0 + k(vx − v*) + bias ahead of CoM.
        land = float(com[0]) + vx / max(omega0, 1e-3) + self.k_v * (vx - self.vx_des) + self.step_bias
        # Keep a visible step relative to the swing toe, clamp for IK reach.
        land = max(land, start_x + CP_LAND_MIN)
        land = min(land, start_x + CP_LAND_MAX)
        land = max(land, float(com[0]) + 0.005)
        return land

    def _should_start_swing(self) -> bool:
        if self._stance_t < self.stance_min:
            return False
        if self._stance_t >= self.stance_max:
            return True
        # CL: step early if we are slow (need a new foothold ahead of CoM).
        if self.closed_loop and self._vx() < 0.5 * self.vx_des and self._stance_t >= self.stance_min:
            return True
        return False

    def _begin_swing(self) -> None:
        swing = self._next_swing_finger()
        start = self._tip(swing).copy()
        start[2] = max(float(start[2]), 0.0)
        land = start.copy()
        land[0] = self._raibert_land_x(float(start[0]))
        land[2] = 0.0
        if not self.planar:
            land[1] = float(start[1])
        self._swing_finger = swing
        self._swing_start = start
        self._swing_land = land
        self._swing_t = 0
        self.state = "swing"

    def _finish_swing(self) -> None:
        f = self._swing_finger
        if f is not None and self._swing_land is not None:
            tip = self._tip(f).copy()
            tip[2] = 0.0
            planted = self._swing_land.copy()
            env = self._env()
            if env is not None:
                fi = list(FINGERS).index(f)
                flags = env._contact_flags(0.05)
                if fi < len(flags) and flags[fi] > 0.5:
                    planted = tip
            self.foothold[f] = planted
        self._swing_i += 1
        self._swing_finger = None
        self._swing_start = None
        self._swing_land = None
        self._swing_t = 0
        self._stance_t = 0
        self.state = "stance"

    def _targets_stance(self, *, slip: bool = True) -> dict[str, np.ndarray]:
        targets: dict[str, np.ndarray] = {}
        dx = -self.stance_slip if slip else 0.0
        for f in list(self.swing_fingers) + list(self.plant_fingers):
            targets[f] = self.foothold[f].copy()
            targets[f][0] += dx
            targets[f][2] = 0.0
        return targets

    def _targets_swing(self, u: float) -> dict[str, np.ndarray]:
        assert self._swing_finger and self._swing_start is not None and self._swing_land is not None
        targets = self._targets_stance(slip=True)
        targets[self._swing_finger] = swing_bezier(
            self._swing_start, self._swing_land, u, self.step_height
        )
        return targets

    def _apply_stance_push(self, q: np.ndarray, swing: str | None) -> np.ndarray:
        if self.push_mcp == 0.0 and self.push_pip == 0.0:
            return q
        vx_err = float(np.clip(self.vx_des - self._vx(), 0.0, 0.15))
        drive = max(vx_err, 0.3 * self.vx_des)
        support = self._support_fingers(swing)
        if not support:
            return q
        scale = 1.0 / max(len(support), 1)
        for f in support:
            q[_MCP[f]] -= self.push_mcp * drive * scale
            q[_PIP[f]] += self.push_pip * drive * scale
        return q

    def _ik_action(self, obs: np.ndarray, targets: dict[str, np.ndarray], swing: str | None) -> np.ndarray:
        n = len(self.stand_ctrl)
        q = ik_clamp_to_stand(
            self.ik,
            targets,
            self.stand_ctrl,
            np.asarray(obs[0:n], dtype=np.float64),
            swing,
            self.max_joint_delta,
            lock_fingers=self.lock_fingers,
        )
        q = self._apply_stance_push(q, swing)
        if self.closed_loop and self.balance_scale != 0.0:
            q = np.clip(q + self.balance_scale * self.balance.deltas(obs), CTRL_LO, CTRL_HI)
        if self.planar:
            q[6:9] = self.stand_ctrl[6:9]
        return ctrl_to_action(np.clip(q, CTRL_LO, CTRL_HI)).astype(np.float64)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if not self._initialized:
            self.reset()
        self._step_i += 1

        if self.closed_loop and self._recover == 0:
            if abs(self._pitch() - self.pitch_ref) > self.pitch_tol or self._palm_dragging():
                self._recover = self.recover_steps

        if self._recover > 0:
            self._recover -= 1
            self.state = "recover"
            return self._hold_stand(obs)

        if self.state == "recover":
            self._capture_footholds()
            self._stance_t = 0
            self.state = "stance"

        if self.state == "settle":
            if self._step_i >= self.settle_steps:
                self._capture_footholds()
                self._stance_t = 0
                self.state = "stance"
            return self._hold_stand(obs)

        if self.state == "stance":
            self._stance_t += 1
            for f in list(self.swing_fingers) + list(self.plant_fingers):
                tip = self._tip(f).copy()
                tip[2] = 0.0
                if f not in self.foothold:
                    self.foothold[f] = tip
                else:
                    self.foothold[f] = 0.9 * self.foothold[f] + 0.1 * tip
                    self.foothold[f][2] = 0.0
            if self._should_start_swing():
                self._begin_swing()
            else:
                return self._ik_action(obs, self._targets_stance(), swing=None)

        if self.state == "swing":
            self._swing_t += 1
            u = float(np.clip(self._swing_t / max(self.swing_steps, 1), 0.0, 1.0))
            action = self._ik_action(obs, self._targets_swing(u), swing=self._swing_finger)
            done = u >= 1.0
            if not done and self._swing_finger is not None:
                env = self._env()
                if env is not None and self._swing_t > self.swing_steps // 2:
                    fi = list(FINGERS).index(self._swing_finger)
                    flags = env._contact_flags(0.05)
                    if fi < len(flags) and flags[fi] > 0.5 and u > 0.55:
                        done = True
            if done:
                self._finish_swing()
            return action

        return self._hold_stand(obs)


class OpenLoopRaibertWalk2D(_BaseRaibertWalk):
    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        kwargs.pop("planar", None)
        super().__init__(model, data, dt, planar=True, closed_loop=False, **kwargs)


class ClosedLoopRaibertWalk2D(_BaseRaibertWalk):
    """Planar Raibert with saved distance-tuned defaults; kwargs override them."""

    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        kwargs.pop("planar", None)
        super().__init__(model, data, dt, planar=True, closed_loop=True,
                         **(PLANAR_CL_DEFAULTS | kwargs))


def _spatial_defaults(kwargs: dict) -> dict:
    kwargs.setdefault("stance_slip", 0.001)
    kwargs.setdefault("push_mcp", 0.04)
    kwargs.setdefault("push_pip", 0.01)
    kwargs.setdefault("step_bias", 0.025)
    kwargs.setdefault("vx_des", 0.04)
    return kwargs


class OpenLoopRaibertWalk3D(_BaseRaibertWalk):
    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        kwargs.pop("planar", None)
        super().__init__(model, data, dt, planar=False, closed_loop=False, **_spatial_defaults(kwargs))


class ClosedLoopRaibertWalk3D(_BaseRaibertWalk):
    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        kwargs.pop("planar", None)
        super().__init__(model, data, dt, planar=False, closed_loop=True, **_spatial_defaults(kwargs))
