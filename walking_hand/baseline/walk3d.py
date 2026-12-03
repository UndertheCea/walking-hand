"""3D (spatial / unlocked) force-MPC + Bézier swing — tripod gait."""
from __future__ import annotations

import mujoco
import numpy as np

from walking_hand.baseline.finger_ik import FINGERS, FingerIK
from walking_hand.baseline.force_mpc import (
    ForceMPCGains,
    allocate_grfs,
    desired_com_wrench,
    grfs_to_joint_delta,
    swing_bezier,
)
from walking_hand.baseline.stand2d import (
    CTRL_HI,
    CTRL_LO,
    STAND_CTRL,
    ctrl_to_action,
)
from walking_hand.baseline.stand3d import Stand3DController

_FINGER_SLICE = {
    "index": slice(0, 3),
    "middle": slice(3, 6),
    "ring": slice(6, 9),
}
_FINGER_MCP = {"index": 1, "middle": 4, "ring": 7}
_FINGER_PIP = {"index": 2, "middle": 5, "ring": 8}
# Tripod (3F): 120° offsets. Two-finger: index/middle alternate (π); ring unused.
_PHASE_OFFSET_3 = {
    "index": 0.0,
    "middle": 2.0 * np.pi / 3.0,
    "ring": 4.0 * np.pi / 3.0,
}
_PHASE_OFFSET_2 = {
    "index": 0.0,
    "middle": np.pi,
    "ring": None,  # curled / locked by env
}


def _smooth01(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * (3.0 - 2.0 * s)


def _leg_phase(phi: float, duty: float) -> tuple[str, float]:
    phi = phi % (2.0 * np.pi)
    swing = (1.0 - duty) * 2.0 * np.pi
    if phi < swing:
        return "swing", phi / max(swing, 1e-9)
    return "stance", (phi - swing) / max(2.0 * np.pi - swing, 1e-9)


class Walk3DController:
    """3D (spatial / unlocked) force-MPC + Bézier swing — tripod gait."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        dt: float,
        frequency: float = 0.22,
        step_length: float = 0.014,
        step_height: float = 0.012,
        # >2/3 so swing windows do not overlap (always ≥2 stance tips).
        duty: float = 0.72,
        max_joint_delta: float = 0.35,
        min_palm_height: float = 0.075,
        swing_curl_mcp: float = 0.35,
        swing_curl_pip: float = 0.40,
        settle_steps: int = 35,
        force_gains: ForceMPCGains | None = None,
        balance_scale: float = 0.35,
        balance: Stand3DController | None = None,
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
        self.swing_curl_mcp = float(swing_curl_mcp)
        self.swing_curl_pip = float(swing_curl_pip)
        self.settle_steps = int(settle_steps)
        self.force_gains = force_gains or ForceMPCGains()
        self.balance_scale = balance_scale
        self.balance = balance or Stand3DController()
        self.stand_ctrl = STAND_CTRL.copy()
        self.phase = 0.0
        self._step_i = 0
        self.ik = FingerIK(model, data)
        self.palm_id = model.body("palm").id
        self.tip_palm0 = {f: None for f in FINGERS}
        self.foothold = {f: None for f in FINGERS}
        self._prev_mode = {f: "stance" for f in FINGERS}
        self._swing_start = {f: None for f in FINGERS}
        self._settled = False
        self.posture = None
        self._initialized = False
        self._env_ref = None
        try:
            self._kp = float(np.mean(model.actuator_gainprm[:, 0]))
            if self._kp <= 1e-6:
                self._kp = 8.0
        except Exception:
            self._kp = 8.0
        self.force_gains.actuator_kp = self._kp

    def reset(self):
        mujoco.mj_forward(self.model, self.data)
        R = self.data.xmat[self.palm_id].reshape(3, 3)
        p = self.data.xpos[self.palm_id]
        for f in FINGERS:
            tip = self.ik.tip_world(f)
            self.tip_palm0[f] = R.T @ (tip - p)
            fh = tip.copy()
            fh[2] = 0.0
            self.foothold[f] = fh
            self._prev_mode[f] = "stance"
            self._swing_start[f] = None
        # Start mid-stance so force-MPC does not swing immediately.
        self.phase = (1.0 - self.duty) * 2.0 * np.pi + 0.4 * self.duty * 2.0 * np.pi
        self._step_i = 0
        self._settled = False
        self.posture = None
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

    def _triple_contact(self) -> bool:
        env = self._env()
        if env is None:
            return True
        flags = env._contact_flags(0.08)[env.active_tip_idx]
        return bool(np.all(flags > 0.5))

    def _phase_offsets(self) -> dict:
        env = self._env()
        n_f = int(getattr(env, "n_fingers", 3)) if env is not None else 3
        return _PHASE_OFFSET_2 if n_f <= 2 else _PHASE_OFFSET_3

    def _walk_fingers(self) -> tuple[str, ...]:
        env = self._env()
        n_f = int(getattr(env, "n_fingers", 3)) if env is not None else 3
        return FINGERS[:n_f]

    def _all_stance_phase(self) -> float:
        offsets = self._phase_offsets()
        fingers = self._walk_fingers()
        for i in range(400):
            ph = 2.0 * np.pi * i / 400.0
            ok = True
            for f in fingers:
                off = offsets[f]
                if off is None:
                    continue
                if _leg_phase(ph + off, self.duty)[0] != "stance":
                    ok = False
                    break
            if ok:
                return ph
        return 0.0

    def _yaw(self) -> float:
        env = self._env()
        if env is None or getattr(env, "root_yaw_adr", None) is None:
            return 0.0
        return float(env.data.qpos[env.root_yaw_adr])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if not self._initialized:
            self.reset()

        self._step_i += 1
        if not self._settled:
            ready = self._step_i >= self.settle_steps and self._triple_contact()
            timed_out = self._step_i >= max(self.settle_steps * 3, 150)
            if ready or timed_out:
                self._settled = True
                env = self._env()
                if env is not None:
                    _, pitch = env._roll_pitch()
                    self.force_gains.pitch_ref = float(pitch)
                R = self.data.xmat[self.palm_id].reshape(3, 3)
                p = self.data.xpos[self.palm_id]
                for f in FINGERS:
                    tip = self.ik.tip_world(f)
                    self.tip_palm0[f] = R.T @ (tip - p)
                    fh = tip.copy()
                    fh[2] = 0.0
                    self.foothold[f] = fh
                    self._prev_mode[f] = "stance"
                n = len(self.stand_ctrl)
                self.posture = np.clip(np.asarray(obs[0:n], dtype=np.float64), CTRL_LO, CTRL_HI)
                self.phase = self._all_stance_phase()
                return self._hold_stand(obs)
            return self._hold_stand(obs)

        if self._height_from_obs(obs) < self.min_palm_height:
            self.phase += 0.15 * self.omega * self.dt
            return self._hold_stand(obs)

        env = self._env()
        R = self.data.xmat[self.palm_id].reshape(3, 3)
        p = self.data.xpos[self.palm_id]
        L = self.step_length
        H = self.step_height
        n = len(self.stand_ctrl)
        world_x = np.array([1.0, 0.0, 0.0])
        posture = self.posture if self.posture is not None else self.stand_ctrl
        q = posture.copy()
        mask = np.ones(n, dtype=np.float64)
        stance_mask = np.zeros(3, dtype=bool)
        finger_ids = {"index": 0, "middle": 1, "ring": 2}
        swing_targets: dict[str, np.ndarray] = {}
        offsets = self._phase_offsets()
        walk_fingers = self._walk_fingers()

        for f in walk_fingers:
            sl = _FINGER_SLICE[f]
            t0 = self.tip_palm0[f]
            follow = p + R @ t0
            follow[2] = 0.0
            fi = finger_ids[f]
            off = offsets[f]
            if off is None:
                continue
            mode, s = _leg_phase(self.phase + off, self.duty)
            u = _smooth01(s)
            if mode == "swing":
                if self._prev_mode[f] != "swing":
                    start = self.ik.tip_world(f).copy()
                    start[2] = max(float(start[2]), 0.0)
                    self._swing_start[f] = start
                    self.foothold[f] = start.copy()
                    self.foothold[f][2] = 0.0
                start = self._swing_start[f]
                land = follow + 0.75 * L * world_x
                land[2] = 0.0
                tip = swing_bezier(start, land, u, H)
                swing_targets[f] = tip
                a = float(np.clip(tip[2] / max(H, 1e-6), 0.0, 1.0))
                q[_FINGER_MCP[f]] = posture[_FINGER_MCP[f]] + self.swing_curl_mcp * a
                q[_FINGER_PIP[f]] = posture[_FINGER_PIP[f]] + self.swing_curl_pip * a
                mask[sl] = 0.05
                if u > 0.9:
                    self.foothold[f] = land.copy()
            else:
                if self._prev_mode[f] == "swing":
                    tip_now = self.ik.tip_world(f).copy()
                    tip_now[2] = 0.0
                    self.foothold[f] = tip_now
                stance_mask[fi] = True
                mask[sl] = 1.0
            self._prev_mode[f] = mode

        if swing_targets:
            q_seed = np.asarray(obs[0:n], dtype=np.float64)
            targets = dict(swing_targets)
            tips_now = {f: self.ik.tip_world(f) for f in walk_fingers}
            for f in walk_fingers:
                if stance_mask[finger_ids[f]]:
                    targets[f] = tips_now[f].copy()
                    targets[f][2] = 0.0
            q_ik = self.ik.solve(targets, q_seed=q_seed)
            for f in swing_targets:
                q[_FINGER_SLICE[f]] = q_ik[_FINGER_SLICE[f]]

        if env is not None and np.any(stance_mask):
            contact = env._contact_flags(0.08) > 0.5
            n_support = int(np.sum(stance_mask & contact))
            min_support = 1 if len(walk_fingers) == 2 else 2
            if n_support < min_support or abs(float(env._roll_pitch()[0])) > 0.40:
                self.phase += 0.05 * self.omega * self.dt
                return self._hold_stand(obs)

            com = env._subtree_com()
            tips = env._tip_positions()
            com_vel = env._base_linvel_world()
            com_rel = env._com_in_support()
            roll, pitch = env._roll_pitch()
            yaw = self._yaw()
            gyro = np.asarray(obs[2 * n + 3 : 2 * n + 6], dtype=np.float64)
            mass = float(self.model.body_subtreemass[env.base_id])
            F_des, tau_des = desired_com_wrench(
                mass=mass,
                com_vel=com_vel,
                com_rel=com_rel,
                palm_height=float(env._palm_height()),
                roll=float(roll),
                pitch=float(pitch),
                yaw=yaw,
                gyro_palm=gyro,
                gains=self.force_gains,
            )
            grfs = allocate_grfs(tips, com, stance_mask, F_des, tau_des, self.force_gains)
            J = env.tip_jacobians()
            dq_f = grfs_to_joint_delta(J, grfs, self.force_gains)
            vx_err = float(np.clip(self.force_gains.vx_des - float(com_vel[0]), 0.0, 0.12))
            n_st = max(int(np.sum(stance_mask)), 1)
            for f in walk_fingers:
                if not stance_mask[finger_ids[f]]:
                    continue
                q[_FINGER_SLICE[f]] = posture[_FINGER_SLICE[f]] + dq_f[_FINGER_SLICE[f]]
                q[_FINGER_MCP[f]] -= (0.55 / n_st) * vx_err
                q[_FINGER_PIP[f]] += (0.20 / n_st) * vx_err

        bal = self.balance_scale * self.balance.deltas(obs) * mask
        q = np.clip(q + bal, CTRL_LO, CTRL_HI)
        self.phase += self.omega * self.dt
        return ctrl_to_action(q).astype(np.float64)
