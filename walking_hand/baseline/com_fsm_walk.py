"""CoM-in-support FSM walk: foothold tip IK (compare against clocked tip-IK gait).

States
------
settle → stance → swing → stance → …
CL also: recover (hold stand) if pitch drifts or palm drags.

- **Stance:** hold contact tips at world footholds; wait until CoM is over the
  upcoming support (CL) or a dwell timer expires (OL); then swing a rear finger.
- **Swing:** Bézier tip path to a forward foothold; other walking tips stay planted.
- **2D:** index/middle alternate; ring locked curled.
- **3D:** index/middle swing; ring always planted (tripod when both stance).
"""
from __future__ import annotations

import mujoco
import numpy as np

from walking_hand.baseline.finger_ik import FINGERS, FingerIK
from walking_hand.baseline.force_mpc import swing_bezier
from walking_hand.baseline.gait_core import (
    FINGER_SLICE,
    GAIT_BALANCE_SCALE,
    GAIT_MAX_JOINT_DELTA,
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

# FSM gait — grid-tuned on planar CL (5 seeds × 60 s): L=4 cm, slip=4 mm, push≈0.10
# → ~11 cm forward @ ~10.3 cm palm vs tip-IK ~6 cm. Too much slip (≥6 mm) kills progress.
FSM_STEP_LENGTH = 0.0400
FSM_STEP_HEIGHT = 0.008
FSM_STANCE_MIN = 15
FSM_STANCE_MAX = 45
FSM_SWING_STEPS = 24
FSM_COM_MARGIN = 0.012
FSM_BALANCE_SCALE = max(GAIT_BALANCE_SCALE, 0.06)
FSM_VX_DES = 0.05
FSM_PUSH_MCP = 0.10
FSM_PUSH_PIP = 0.03
FSM_STANCE_SLIP = 0.004  # tip targets behind plant → forward body reaction
FSM_MAX_JOINT_DELTA = 0.15

# Actuator indices: finger → (abd, mcp, pip) within 9-D ctrl.
_MCP = {"index": 1, "middle": 4, "ring": 7}
_PIP = {"index": 2, "middle": 5, "ring": 8}


class _BaseComFsmWalk:
    """Shared CoM / foothold FSM for planar (2F) and spatial (3F) walk."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        dt: float,
        *,
        planar: bool,
        closed_loop: bool,
        step_length: float = FSM_STEP_LENGTH,
        step_height: float = FSM_STEP_HEIGHT,
        stance_min: int = FSM_STANCE_MIN,
        stance_max: int = FSM_STANCE_MAX,
        swing_steps: int = FSM_SWING_STEPS,
        com_margin: float = FSM_COM_MARGIN,
        max_joint_delta: float = FSM_MAX_JOINT_DELTA,
        settle_steps: int = GAIT_SETTLE_STEPS,
        balance_scale: float = FSM_BALANCE_SCALE,
        recover_steps: int = GAIT_RECOVER_STEPS,
        pitch_tol: float = GAIT_PITCH_TOL,
        pitch_ref: float = GAIT_PITCH_REF,
        vx_des: float = FSM_VX_DES,
        push_mcp: float = FSM_PUSH_MCP,
        push_pip: float = FSM_PUSH_PIP,
        stance_slip: float = FSM_STANCE_SLIP,
        balance=None,
    ):
        self.model = model
        self.data = data
        self.dt = float(dt)
        self.planar = bool(planar)
        self.closed_loop = bool(closed_loop)
        self.step_length = float(step_length)
        self.step_height = float(step_height)
        self.stance_min = int(stance_min)
        self.stance_max = int(stance_max)
        self.swing_steps = int(swing_steps)
        self.com_margin = float(com_margin)
        self.max_joint_delta = float(max_joint_delta)
        self.settle_steps = int(settle_steps)
        self.balance_scale = float(balance_scale) if closed_loop else 0.0
        self.recover_steps = int(recover_steps) if closed_loop else 0
        self.pitch_tol = float(pitch_tol)
        self.pitch_ref = float(pitch_ref)
        self.vx_des = float(vx_des)
        # Stance propulsion runs in both OL and CL.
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
        if self._env_ref is not None:
            return self._env_ref
        return getattr(self.balance, "env", None)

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
        if env is None or not hasattr(env, "_palm_dragging"):
            return False
        return bool(env._palm_dragging())

    def _tip(self, finger: str) -> np.ndarray:
        return self.ik.tip_world(finger)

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
        """Strict alternate index/middle (stable cadence)."""
        return self.swing_fingers[self._swing_i % len(self.swing_fingers)]

    def _support_fingers(self, swing: str | None) -> list[str]:
        out = []
        for f in self.swing_fingers:
            if f != swing:
                out.append(f)
        out.extend(self.plant_fingers)
        return out

    def _com_ok_for_swing(self, swing: str) -> bool:
        """True if CoM has shifted onto the upcoming stance support (ready to lift rear)."""
        env = self._env()
        if env is None:
            return True
        support = self._support_fingers(swing)
        if not support:
            return True
        tips = np.stack([self.foothold.get(f, self._tip(f)) for f in support], axis=0)
        mid = tips.mean(axis=0)
        com = env._subtree_com()
        # Prefer CoM at/past support centroid in +x (loaded onto stance before lift).
        if self.planar:
            return float(com[0]) >= float(mid[0]) - self.com_margin
        dx = float(com[0] - mid[0])
        dy = float(com[1] - mid[1])
        return dx >= -self.com_margin and abs(dy) <= self.com_margin

    def _should_start_swing(self) -> bool:
        if self._stance_t < self.stance_min:
            return False
        swing = self._next_swing_finger()
        if self.closed_loop:
            if self._com_ok_for_swing(swing):
                return True
            return self._stance_t >= self.stance_max
        # OL: fixed dwell cadence (stance push still runs).
        return self._stance_t >= max(self.stance_min, self.stance_max // 2)

    def _begin_swing(self) -> None:
        swing = self._next_swing_finger()
        start = self._tip(swing).copy()
        start[2] = max(float(start[2]), 0.0)
        land = self.foothold.get(swing, start).copy()
        land[0] = float(start[0]) + self.step_length
        # Place foothold ahead of CoM when possible so the body follows the step.
        env = self._env()
        if env is not None:
            com_x = float(env._subtree_com()[0])
            land[0] = max(land[0], com_x + 0.5 * self.step_length)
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
            # Prefer measured plant if contact-ish; else planned land.
            env = self._env()
            planted = self._swing_land.copy()
            if env is not None:
                names = list(FINGERS)
                fi = names.index(f)
                flags = env._contact_flags(0.05)
                if fi < len(flags) and flags[fi] > 0.5:
                    planted = tip
                else:
                    planted = self._swing_land.copy()
            self.foothold[f] = planted
        self._swing_i += 1
        self._swing_finger = None
        self._swing_start = None
        self._swing_land = None
        self._swing_t = 0
        self._stance_t = 0
        self.state = "stance"

    def _targets_stance(self, *, slip: bool = True) -> dict[str, np.ndarray]:
        """Stance tip targets; optional rearward slip for forward body reaction."""
        targets: dict[str, np.ndarray] = {}
        dx = -self.stance_slip if slip else 0.0
        for f in list(self.swing_fingers) + list(self.plant_fingers):
            targets[f] = self.foothold[f].copy()
            targets[f][0] += dx
            targets[f][2] = 0.0
        return targets

    def _targets_swing(self, u: float) -> dict[str, np.ndarray]:
        assert self._swing_finger is not None
        assert self._swing_start is not None and self._swing_land is not None
        # Stance fingers keep slip push; swing finger follows Bézier to land.
        targets = self._targets_stance(slip=True)
        tip = swing_bezier(self._swing_start, self._swing_land, u, self.step_height)
        targets[self._swing_finger] = tip
        return targets

    def _vx(self) -> float:
        env = self._env()
        if env is None or not hasattr(env, "_base_linvel_world"):
            return 0.0
        return float(env._base_linvel_world()[0])

    def _apply_stance_push(self, q: np.ndarray, swing: str | None) -> np.ndarray:
        """Light MCP/PIP bias on stance fingers to help forward shove."""
        if self.push_mcp == 0.0 and self.push_pip == 0.0:
            return q
        vx_err = float(np.clip(self.vx_des - self._vx(), 0.0, 0.12))
        drive = max(vx_err, 0.25 * self.vx_des)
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
            # Leave recover into stance with refreshed footholds.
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
            # Refresh stance footholds lightly toward measured tips (avoid drift).
            for f in list(self.swing_fingers) + list(self.plant_fingers):
                tip = self._tip(f).copy()
                tip[2] = 0.0
                if f not in self.foothold:
                    self.foothold[f] = tip
                else:
                    self.foothold[f] = 0.85 * self.foothold[f] + 0.15 * tip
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


class OpenLoopComFsmWalk2D(_BaseComFsmWalk):
    """Planar CoM-FSM walk, open-loop (time-triggered steps)."""

    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        kwargs.pop("planar", None)
        super().__init__(model, data, dt, planar=True, closed_loop=False, **kwargs)


class ClosedLoopComFsmWalk2D(_BaseComFsmWalk):
    """Planar CoM-FSM walk, closed-loop (CoM trigger + lean + recover)."""

    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        kwargs.pop("planar", None)
        super().__init__(model, data, dt, planar=True, closed_loop=True, **kwargs)


def _spatial_defaults(kwargs: dict) -> dict:
    """Unlocked pitch collapses under strong planar-style slip/push; keep mild."""
    kwargs.setdefault("stance_slip", 0.0)
    kwargs.setdefault("push_mcp", 0.0)
    kwargs.setdefault("push_pip", 0.0)
    kwargs.setdefault("step_length", 0.025)
    return kwargs


class OpenLoopComFsmWalk3D(_BaseComFsmWalk):
    """Spatial CoM-FSM walk, open-loop (ring planted)."""

    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        kwargs.pop("planar", None)
        super().__init__(model, data, dt, planar=False, closed_loop=False, **_spatial_defaults(kwargs))


class ClosedLoopComFsmWalk3D(_BaseComFsmWalk):
    """Spatial CoM-FSM walk, closed-loop (CoM trigger + lean + recover)."""

    def __init__(self, model, data, dt, **kwargs):
        kwargs.pop("closed_loop", None)
        kwargs.pop("planar", None)
        super().__init__(model, data, dt, planar=False, closed_loop=True, **_spatial_defaults(kwargs))
