"""Gymnasium env: the Thing hand walking on index, middle, and ring fingertips.

One class covers both RL variants in the proposal. They differ only in the
observation, so with the same seed and settings both see identical physics:

    tactile=False   joint state + palm IMU + previous action        (pure RL)
    tactile=True    the same + fingertip touch forces               (tactile RL)

Action: 9 values in [-1, 1], mapped linearly onto each position actuator's
ctrlrange (index/middle/ring × abd, mcp, pip). DIP follows PIP through the
model's 0.7 coupling. Control runs at 1 / (timestep * frame_skip) = 50 Hz.

World frame: +x is forward (the fingers point along +x at reset), +z is up.

Base modes (``base_mode`` / scene selection):
    planar   slide x, slide z, hinge pitch (y and yaw locked) — original v1
    spatial  slide x/y/z + hinge yaw/pitch/roll (y and yaw unlocked)
    free     6-DOF freejoint

Each walking finger has exactly 3 motors: MCP abduction, MCP flexion, PIP flexion
(DIP is passively coupled). ``finger_config`` selects how many walking fingers:

    finger_config="2"   index + middle (ring curled / held fixed) → 6 active motors
    finger_config="3"   index + middle + ring                     → 9 active motors
"""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "thing_hand"
DEFAULT_SCENES = {
    "planar": MODEL_DIR / "scene.xml",
    "spatial": MODEL_DIR / "scene_spatial.xml",
    "free": MODEL_DIR / "scene_free.xml",
}

ACTUATED_JOINTS = [
    "index_abd", "index_mcp", "index_pip",
    "middle_abd", "middle_mcp", "middle_pip",
    "ring_abd", "ring_mcp", "ring_pip",
]
TOUCH_SENSORS = ["index_touch", "middle_touch", "ring_touch"]
TIP_SITES = ["index_tip", "middle_tip", "ring_tip"]
FINGER_NAMES = ("index", "middle", "ring")

# Planar stand ctrl / lock targets (Austin fingertip-balance pose; indices 0, 3, 6 = abds).
STAND_CTRL = np.array(
    [-0.0696, 0.7723, 0.0860, -0.1107, 1.0872, 0.1367, 0.0000, 1.4500, 1.4000],
    dtype=np.float64,
)
# Curl ring off the floor for two-finger runs (abd, mcp, pip held fixed).
RING_CURL_CTRL = np.array([0.0, 1.45, 1.40], dtype=np.float64)

# Palm mass budgets: 3 motors/finger × n_fingers (kg).
PALM_MASS = {"2": 0.226, "3": 0.280}  # 6-motor / 9-motor
PALM_MASS_6 = PALM_MASS["2"]
PALM_MASS_9 = PALM_MASS["3"]

VALID_FINGER_CONFIGS = {"2", "3"}


def _has_joint(model: mujoco.MjModel, name: str) -> bool:
    try:
        model.joint(name)
        return True
    except KeyError:
        return False


def _detect_base_mode(model: mujoco.MjModel) -> str:
    if _has_joint(model, "root") and model.jnt_type[model.joint("root").id] == mujoco.mjtJoint.mjJNT_FREE:
        return "free"
    if model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
        return "free"
    # spatial unlocks y + yaw (has root_y and root_yaw).
    if _has_joint(model, "root_y") and _has_joint(model, "root_yaw"):
        return "spatial"
    if _has_joint(model, "root_x"):
        if _has_joint(model, "root_roll") and not _has_joint(model, "root_y"):
            raise ValueError("legacy roll-only base is no longer supported; use planar or spatial")
        return "planar"
    raise ValueError("unrecognized base joint layout")


class ThingHandWalkEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        scene_path: str | Path | None = None,
        base_mode: str = "spatial",
        finger_config: str = "3",  # "2" index+middle; "3" +ring (always 3 motors/finger)
        obs_layout: str = "v2",  # v1 core; v2: + roll/pitch, com-in-support, contacts
        tactile: bool = False,
        frame_skip: int = 10,
        # Reward weights (starting point, expect to tune).
        forward_reward_weight: float = 20.0,
        alive_bonus: float = 0.05,
        ctrl_cost_weight: float = 1e-3,
        action_rate_cost_weight: float = 1e-2,
        upright_cost_weight: float = 0.1,
        # Extra 3D / locomotion shaping (0 keeps v1 behaviour).
        lateral_vel_cost_weight: float = 0.0,
        angvel_cost_weight: float = 0.0,
        com_lateral_cost_weight: float = 0.0,
        contact_bonus_weight: float = 0.0,
        height_track_weight: float = 0.0,
        target_palm_height: float = 0.10,
        drag_penalty_weight: float = 0.0,
        # Termination thresholds.
        min_palm_height: float = 0.03,
        min_upright: float = 0.3,
        max_abs_roll: float | None = None,
        max_abs_pitch_err: float | None = None,
        # Randomization. friction_range=None keeps the scene's floor friction.
        friction_range: tuple[float, float] | None = None,
        reset_noise_scale: float = 0.02,
        # External pushes on the palm. push_force_range=None disables them.
        push_force_range: tuple[float, float] | None = None,
        push_interval_range: tuple[float, float] = (1.0, 3.0),
        push_duration: float = 0.1,
        push_axis: str = "horizontal",  # horizontal | lateral | sagittal
        tactile_scale: float = 1.0,
        render_mode: str | None = None,
        width: int = 640,
        height: int = 480,
    ):
        if base_mode not in DEFAULT_SCENES:
            raise ValueError(f"base_mode must be one of {tuple(DEFAULT_SCENES)}, got {base_mode!r}")
        finger_config = str(finger_config)
        if finger_config not in VALID_FINGER_CONFIGS:
            raise ValueError(
                f"finger_config must be one of {sorted(VALID_FINGER_CONFIGS)}, got {finger_config!r}"
            )
        if obs_layout not in ("v1", "v2"):
            raise ValueError("obs_layout must be 'v1' or 'v2'")

        scene = Path(scene_path) if scene_path is not None else DEFAULT_SCENES[base_mode]
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.base_mode = _detect_base_mode(m)
        if scene_path is None and self.base_mode != base_mode:
            raise RuntimeError(f"scene {scene} detected as {self.base_mode}, expected {base_mode}")
        self.finger_config = finger_config
        self.n_fingers = int(finger_config)
        self.n_motors = 3 * self.n_fingers  # always 3 motors per walking finger
        self.active_fingers = FINGER_NAMES[: self.n_fingers]
        self.active_tip_idx = np.arange(self.n_fingers, dtype=int)
        self.obs_layout = obs_layout
        self.tactile = tactile
        self.frame_skip = frame_skip
        self.dt = m.opt.timestep * frame_skip
        self.metadata = {**self.metadata, "render_fps": int(round(1.0 / self.dt))}

        self.forward_reward_weight = forward_reward_weight
        self.alive_bonus = alive_bonus
        self.ctrl_cost_weight = ctrl_cost_weight
        self.action_rate_cost_weight = action_rate_cost_weight
        self.upright_cost_weight = upright_cost_weight
        self.lateral_vel_cost_weight = lateral_vel_cost_weight
        self.angvel_cost_weight = angvel_cost_weight
        self.com_lateral_cost_weight = com_lateral_cost_weight
        self.contact_bonus_weight = contact_bonus_weight
        self.height_track_weight = height_track_weight
        self.target_palm_height = target_palm_height
        self.drag_penalty_weight = drag_penalty_weight
        self.min_palm_height = min_palm_height
        self.min_upright = min_upright
        self.max_abs_roll = max_abs_roll
        self.max_abs_pitch_err = max_abs_pitch_err
        self.friction_range = friction_range
        self.reset_noise_scale = reset_noise_scale
        self.push_force_range = push_force_range
        self.push_interval_range = push_interval_range
        self.push_duration = push_duration
        self.push_axis = push_axis
        self.tactile_scale = tactile_scale

        # Indices into the model.
        self.palm_id = m.body("palm").id
        self.base_id = m.body("base").id
        self.imu_site = m.site("imu").id
        self.tip_sites = np.array([m.site(s).id for s in TIP_SITES])
        self.n_tips = len(TIP_SITES)
        self.floor_geom = m.geom("floor").id
        self.palm_col = m.geom("palm_col").id
        self.nominal_friction = m.geom_friction[self.floor_geom].copy()
        self.nominal_palm_mass = float(m.body_mass[self.palm_id])
        self.nominal_palm_inertia = m.body_inertia[self.palm_id].copy()
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ACTUATED_JOINTS])
        self.vadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ACTUATED_JOINTS])
        self.ctrl_lo = m.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[:, 1].copy()
        self.init_key = m.key("stand").id if m.nkey > 0 else None
        self._configure_base_addresses()
        self._apply_palm_mass()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(m.nu,), dtype=np.float32)
        # v1 obs: q(n) qd(n) g_palm(3) gyro(3) v_palm(3) height(1) prev_a(n) [+ tactile]
        # v2 adds: roll/pitch(2), com-in-support xy(2), contact flags(n_tips)
        n = int(m.nu)
        self._core_obs_dim = n + n + 3 + 3 + 3 + 1 + n
        self._height_idx = 2 * n + 9
        self._extra_obs_dim = (2 + 2 + self.n_tips) if obs_layout == "v2" else 0
        obs_dim = self._core_obs_dim + self._extra_obs_dim + (len(TOUCH_SENSORS) if tactile else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float64)

        self.render_mode = render_mode
        self.width, self.height = width, height
        self._renderer = None
        self._viewer = None

        self.prev_action = np.zeros(m.nu)
        self.next_push_time = np.inf
        self.push_end_time = -1.0
        self.push_force = np.zeros(3)

    def _configure_base_addresses(self):
        m = self.model
        if self.base_mode in ("planar", "spatial"):
            self.root_x_adr = m.jnt_qposadr[m.joint("root_x").id]
            self.root_z_adr = m.jnt_qposadr[m.joint("root_z").id]
            self.root_x_vadr = m.jnt_dofadr[m.joint("root_x").id]
            self.root_z_vadr = m.jnt_dofadr[m.joint("root_z").id]
            self.root_pitch_adr = m.jnt_qposadr[m.joint("root_pitch").id]
            if self.base_mode == "spatial":
                self.root_y_adr = m.jnt_qposadr[m.joint("root_y").id]
                self.root_y_vadr = m.jnt_dofadr[m.joint("root_y").id]
                self.root_yaw_adr = m.jnt_qposadr[m.joint("root_yaw").id]
                self.root_roll_adr = m.jnt_qposadr[m.joint("root_roll").id]
            else:
                self.root_y_adr = None
                self.root_y_vadr = None
                self.root_yaw_adr = None
                self.root_roll_adr = None
        else:  # free
            j = m.joint("root")
            self.root_x_adr = m.jnt_qposadr[j.id] + 0
            self.root_y_adr = m.jnt_qposadr[j.id] + 1
            self.root_z_adr = m.jnt_qposadr[j.id] + 2
            self.root_x_vadr = m.jnt_dofadr[j.id] + 0
            self.root_y_vadr = m.jnt_dofadr[j.id] + 1
            self.root_z_vadr = m.jnt_dofadr[j.id] + 2
            self.root_pitch_adr = None
            self.root_roll_adr = None
            self.root_yaw_adr = None

    def _apply_palm_mass(self):
        """Scale palm mass/inertia to the 3-motors-per-finger budget."""
        target = PALM_MASS[self.finger_config]
        if abs(self.nominal_palm_mass - target) < 1e-4:
            target = self.nominal_palm_mass
        scale = target / max(self.nominal_palm_mass, 1e-9)
        self.model.body_mass[self.palm_id] = target
        self.model.body_inertia[self.palm_id] = self.nominal_palm_inertia * scale
        mujoco.mj_setConst(self.model, self.data)

    def _lock_targets(self) -> dict[int, float]:
        """Actuator index → held ctrl for non-walking fingers (2F curls the ring)."""
        locks: dict[int, float] = {}
        if self.n_fingers == 2:
            locks[6] = float(RING_CURL_CTRL[0])
            locks[7] = float(RING_CURL_CTRL[1])
            locks[8] = float(RING_CURL_CTRL[2])
        return locks

    # ------------------------------------------------------------------ helpers
    def _action_to_ctrl(self, action):
        a = np.clip(action, -1.0, 1.0)
        ctrl = self.ctrl_lo + (a + 1.0) * 0.5 * (self.ctrl_hi - self.ctrl_lo)
        for i, val in self._lock_targets().items():
            ctrl[i] = val
        return ctrl

    def _palm_rotation(self):
        return self.data.site_xmat[self.imu_site].reshape(3, 3)

    def _base_linvel_world(self):
        """World-frame linear velocity of the base."""
        d = self.data
        if self.base_mode == "free":
            return d.qvel[self.root_x_vadr : self.root_x_vadr + 3].copy()
        y = 0.0 if self.root_y_vadr is None else float(d.qvel[self.root_y_vadr])
        return np.array(
            [float(d.qvel[self.root_x_vadr]), y, float(d.qvel[self.root_z_vadr])]
        )

    def _upright(self):
        """World-z component of the back-of-hand axis: 1 = palm facing the floor, 0 = on its side."""
        return float(self._palm_rotation()[2, 2])

    def _palm_height(self):
        return float(self.data.site_xpos[self.imu_site][2])

    def _touch(self):
        return np.array([self.data.sensor(s).data[0] for s in TOUCH_SENSORS])

    def _roll_pitch(self):
        """Palm roll (about world-x≈finger) and pitch from gravity in the palm frame.

        Using g_palm: at the pitched stand, g_palm ≈ STAND_G. Roll ≈ atan2(g_y, -g_z),
        pitch deviation uses g_x. Returns (roll, pitch) in radians relative to levelled
        palm axes (not relative to the pitched stand).
        """
        R = self._palm_rotation()
        g = R.T @ np.array([0.0, 0.0, -1.0])
        roll = float(np.arctan2(g[1], -g[2] + 1e-12))
        pitch = float(np.arctan2(g[0], -g[2] + 1e-12))
        return roll, pitch

    def _subtree_com(self):
        return self.data.subtree_com[self.base_id].copy()

    def _tip_positions(self):
        return self.data.site_xpos[self.tip_sites].copy()

    def _contact_flags(self, force_thresh: float = 0.05):
        touch = self._touch()
        return (touch > force_thresh).astype(np.float64)

    def _support_midpoint(self):
        """Mean of contacting *active* tips (fallback: active tips)."""
        tips = self._tip_positions()[self.active_tip_idx]
        contacts = self._contact_flags()[self.active_tip_idx]
        if float(np.sum(contacts)) >= 1.0:
            return tips[contacts > 0.5].mean(axis=0)
        return tips.mean(axis=0)

    def _com_in_support(self):
        """CoM horizontal position relative to the support tip centroid (world xy)."""
        com = self._subtree_com()
        mid = self._support_midpoint()
        return np.array([com[0] - mid[0], com[1] - mid[1]])

    def _palm_dragging(self):
        """True if the palm collision geom is in contact with the floor."""
        d, m = self.data, self.model
        for i in range(d.ncon):
            c = d.contact[i]
            geoms = {c.geom1, c.geom2}
            if self.palm_col in geoms and self.floor_geom in geoms:
                return True
        return False

    def _get_obs(self):
        d = self.data
        R = self._palm_rotation()
        roll, pitch = self._roll_pitch()
        com_rel = self._com_in_support()
        contacts = self._contact_flags()
        parts = [
            d.qpos[self.qadr],                 # n actuated joint angles
            d.qvel[self.vadr],                 # n actuated joint velocities
            R.T @ np.array([0.0, 0.0, -1.0]),  # 3 gravity direction in the palm frame
            d.sensor("palm_gyro").data,        # 3 palm angular velocity (palm frame)
            R.T @ self._base_linvel_world(),   # 3 base linear velocity (palm frame)
            [self._palm_height()],             # 1 palm height
            self.prev_action,                  # n previous action
        ]
        if self.obs_layout == "v2":
            parts.extend([[roll, pitch], com_rel, contacts])
        if self.tactile:
            parts.append(np.log1p(self.tactile_scale * self._touch()))
        return np.concatenate(parts)

    def _schedule_push(self):
        if self.push_force_range is None:
            self.next_push_time = np.inf
        else:
            self.next_push_time = self.data.time + self.np_random.uniform(*self.push_interval_range)

    def _sample_push_force(self):
        mag = self.np_random.uniform(*self.push_force_range)
        if self.push_axis == "lateral":
            # World ±y (thumb / anti-thumb).
            sgn = 1.0 if self.np_random.random() < 0.5 else -1.0
            return mag * np.array([0.0, sgn, 0.0])
        if self.push_axis == "sagittal":
            sgn = 1.0 if self.np_random.random() < 0.5 else -1.0
            return mag * np.array([sgn, 0.0, 0.0])
        ang = self.np_random.uniform(0, 2 * np.pi)
        return mag * np.array([np.cos(ang), np.sin(ang), 0.0])

    def _apply_pushes(self):
        d = self.data
        if d.time >= self.next_push_time:
            self.push_force = self._sample_push_force()
            self.push_end_time = d.time + self.push_duration
            self._schedule_push()
        if d.time < self.push_end_time:
            d.xfrc_applied[self.palm_id, :3] = self.push_force
        else:
            d.xfrc_applied[self.palm_id, :3] = 0.0

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        m, d = self.model, self.data

        if self.init_key is not None:
            mujoco.mj_resetDataKeyframe(m, d, self.init_key)
        else:
            mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] += self.np_random.uniform(-1, 1, size=len(self.qadr)) * self.reset_noise_scale

        # Floor friction: explicit option (for evaluation) > random range > nominal.
        friction = self.nominal_friction.copy()
        if "friction" in options:
            friction[0] = options["friction"]
        elif self.friction_range is not None:
            friction[0] = self.np_random.uniform(*self.friction_range)
        m.geom_friction[self.floor_geom] = friction

        d.xfrc_applied[:] = 0.0
        self.push_end_time = -1.0
        self._schedule_push()

        # Start from the actuators holding the reset pose; apply hardware locks.
        hold = np.clip(d.qpos[self.qadr], self.ctrl_lo, self.ctrl_hi)
        for i, val in self._lock_targets().items():
            hold[i] = val
            d.qpos[self.qadr[i]] = val
        # Keep DIP coupling consistent after qpos edits.
        for f, pip_i, dip_name in (
            ("index", 2, "index_dip"),
            ("middle", 5, "middle_dip"),
            ("ring", 8, "ring_dip"),
        ):
            try:
                dip_adr = m.jnt_qposadr[m.joint(dip_name).id]
                d.qpos[dip_adr] = 0.7 * d.qpos[self.qadr[pip_i]]
            except KeyError:
                pass
        d.ctrl[:] = hold
        self.prev_action = 2.0 * (hold - self.ctrl_lo) / (self.ctrl_hi - self.ctrl_lo) - 1.0
        mujoco.mj_forward(m, d)

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info(friction[0])

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        d = self.data
        x_before = d.qpos[self.root_x_adr]
        y_before = 0.0 if self.root_y_adr is None else float(d.qpos[self.root_y_adr])
        d.ctrl[:] = self._action_to_ctrl(action)
        for _ in range(self.frame_skip):
            self._apply_pushes()
            mujoco.mj_step(self.model, d)
        x_vel = (d.qpos[self.root_x_adr] - x_before) / self.dt
        y_now = 0.0 if self.root_y_adr is None else float(d.qpos[self.root_y_adr])
        y_vel = (y_now - y_before) / self.dt

        upright = self._upright()
        height = self._palm_height()
        roll, pitch = self._roll_pitch()
        terminated = bool(height < self.min_palm_height or upright < self.min_upright)
        if self.max_abs_roll is not None and abs(roll) > self.max_abs_roll:
            terminated = True
        if self.max_abs_pitch_err is not None and abs(pitch) > self.max_abs_pitch_err:
            terminated = True

        gyro = np.asarray(d.sensor("palm_gyro").data, dtype=np.float64)
        com_rel = self._com_in_support()
        contacts = self._contact_flags()
        dragging = self._palm_dragging()

        forward = self.forward_reward_weight * x_vel
        ctrl_cost = self.ctrl_cost_weight * float(np.sum(d.actuator_force ** 2))
        rate_cost = self.action_rate_cost_weight * float(np.sum((action - self.prev_action) ** 2))
        upright_cost = self.upright_cost_weight * (1.0 - upright)
        lat_cost = self.lateral_vel_cost_weight * float(y_vel ** 2)
        ang_cost = self.angvel_cost_weight * float(np.sum(gyro ** 2))
        com_cost = self.com_lateral_cost_weight * float(com_rel[1] ** 2)
        contact_bonus = self.contact_bonus_weight * float(np.sum(contacts))
        height_cost = self.height_track_weight * float((height - self.target_palm_height) ** 2)
        drag_cost = self.drag_penalty_weight * float(dragging)
        # Discourage "cheat" standing still when forward reward is requested.
        stall_pen = 0.0
        if self.forward_reward_weight > 0 and abs(x_vel) < 0.005 and height > self.min_palm_height:
            stall_pen = 0.0  # optional; keep 0 unless training sets a weight via subclass
        alive = 0.0 if terminated else self.alive_bonus
        reward = (
            forward
            + alive
            + contact_bonus
            - ctrl_cost
            - rate_cost
            - upright_cost
            - lat_cost
            - ang_cost
            - com_cost
            - height_cost
            - drag_cost
            - stall_pen
        )
        self.prev_action = np.clip(action, -1.0, 1.0)

        info = self._get_info(self.model.geom_friction[self.floor_geom, 0])
        info.update(
            x_velocity=x_vel,
            y_velocity=y_vel,
            reward_forward=forward,
            reward_alive=alive,
            cost_ctrl=ctrl_cost,
            cost_action_rate=rate_cost,
            cost_upright=upright_cost,
            cost_lateral_vel=lat_cost,
            cost_angvel=ang_cost,
            cost_com_lateral=com_cost,
            reward_contact=contact_bonus,
            cost_height=height_cost,
            cost_drag=drag_cost,
            palm_dragging=dragging,
        )
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, False, info

    def _get_info(self, friction):
        roll, pitch = self._roll_pitch()
        tips = self._tip_positions()
        com = self._subtree_com()
        y_pos = 0.0 if self.root_y_adr is None else float(self.data.qpos[self.root_y_adr])
        yaw = (
            float(self.data.qpos[self.root_yaw_adr])
            if getattr(self, "root_yaw_adr", None) is not None
            else 0.0
        )
        return {
            "base_mode": self.base_mode,
            "finger_config": self.finger_config,
            "n_motors": self.n_motors,
            "n_fingers": self.n_fingers,
            "x_position": float(self.data.qpos[self.root_x_adr]),
            "y_position": y_pos,
            "yaw": yaw,
            "palm_height": self._palm_height(),
            "upright": self._upright(),
            "roll": roll,
            "pitch": pitch,
            "touch": self._touch(),
            "contact": self._contact_flags(),
            "com": com,
            "tips": tips,
            "com_in_support": self._com_in_support(),
            "friction": float(friction),
            "pushing": bool(self.data.time < self.push_end_time),
            "palm_dragging": self._palm_dragging(),
        }

    def tip_jacobians(self):
        """Return (n_tips, 3, nu) actuated-joint Jacobians mapping dq_act -> tip world velocity.

        Uses ``mujoco.mj_jacSite`` and columns corresponding to ``ACTUATED_JOINTS`` only.
        """
        m, d = self.model, self.data
        jacp = np.zeros((3, m.nv))
        out = np.zeros((self.n_tips, 3, len(self.vadr)))
        for i, sid in enumerate(self.tip_sites):
            mujoco.mj_jacSite(m, d, jacp, None, int(sid))
            out[i] = jacp[:, self.vadr]
        return out

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, self.width)
                self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, self.height)
                self._renderer = mujoco.Renderer(self.model, self.height, self.width)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer  # needs a display; only loaded for "human"

                self._viewer = viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
