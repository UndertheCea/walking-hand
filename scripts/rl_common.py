"""Helpers shared by the RL training and evaluation scripts.

Not part of the env: nothing here changes what a policy sees or is rewarded
for. It builds envs from a saved config, records provenance (env id, git
commit, library versions) and loads trained PPO policies for evaluation.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # Lets `python scripts/xxx.py` find the walking_hand package without
    # PYTHONPATH (Docker and CI set it; a plain conda shell does not).
    # Spawned worker processes on Windows re-run this module, so they get it too.
    sys.path.insert(0, str(REPO_ROOT))


def parse_kv(pairs: list[str] | None) -> dict:
    """Turn ["alive_bonus=0.2", "tactile_scale=2"] into a dict, parsing values as JSON when possible."""
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise ValueError(f"expected key=value, got {p!r}")
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ""

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
    }


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ["mujoco", "gymnasium", "stable_baselines3", "torch", "numpy"]:
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def provenance() -> dict:
    return {"created": datetime.now().isoformat(timespec="seconds"), "git": git_info(), "versions": versions()}


def json_ready(obj):
    """Make tuples, numpy scalars and arrays JSON-serialisable."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_json(path: Path, data: dict):
    path.write_text(json.dumps(json_ready(data), indent=2), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def to_tuple_ranges(kwargs: dict) -> dict:
    """JSON turns tuples into lists; the env expects tuples for *_range arguments."""
    return {k: (tuple(v) if k.endswith("_range") and isinstance(v, list) else v) for k, v in kwargs.items()}


def make_env(env_id: str, env_kwargs: dict | None = None, render_mode: str | None = None,
             max_episode_steps: int | None = None):
    import gymnasium as gym

    import walking_hand  # noqa: F401  (registers the envs)

    kw = to_tuple_ranges(dict(env_kwargs or {}))
    if render_mode is not None:
        kw["render_mode"] = render_mode
    if max_episode_steps is not None:
        kw["max_episode_steps"] = max_episode_steps  # gym.make argument, not an env kwarg
    return gym.make(env_id, **kw)


def find_model(run_dir: Path, which: str = "best") -> tuple[Path, Path | None]:
    """Return (model.zip, vecnormalize.pkl or None) for a training run.

    which: "best" (EvalCallback's best model, falling back to final), "final",
    or a path to a specific checkpoint .zip.
    """
    run_dir = Path(run_dir)
    if which not in ("best", "final"):
        model = Path(which)
        stem = model.stem  # rl_model_100000_steps -> rl_model_vecnormalize_100000_steps.pkl
        cand = model.with_name(stem.replace("rl_model_", "rl_model_vecnormalize_") + ".pkl")
        return model, (cand if cand.exists() else _first_existing(run_dir / "vecnormalize.pkl"))
    if which == "best" and (run_dir / "best" / "best_model.zip").exists():
        vn = _first_existing(run_dir / "best" / "vecnormalize.pkl", run_dir / "vecnormalize.pkl")
        return run_dir / "best" / "best_model.zip", vn
    return run_dir / "final_model.zip", _first_existing(run_dir / "vecnormalize.pkl")


def _first_existing(*paths):
    for p in paths:
        if p is not None and Path(p).exists():
            return Path(p)
    return None


class PPOPolicy:
    """Wrap a saved SB3 PPO model (plus its VecNormalize obs statistics) as a controller."""

    def __init__(self, model_path: Path, vecnorm_path: Path | None, deterministic: bool = True,
                 residual_scale: float = 0.0, residual_base: str = "reset"):
        import pickle

        from stable_baselines3 import PPO

        self.model = PPO.load(str(model_path), device="cpu")
        self.deterministic = deterministic
        self.residual_scale = float(residual_scale)  # policy trained with ResidualAction: same mapping here
        self.residual_base = residual_base           # see run_residual_base()
        self.base_action = None
        self.obs_rms, self.clip_obs, self.epsilon = None, 10.0, 1e-8
        if vecnorm_path is not None:
            # Read only the statistics so no dummy VecEnv is needed.
            with open(vecnorm_path, "rb") as f:
                vn = pickle.load(f)
            if getattr(vn, "norm_obs", False):
                self.obs_rms = vn.obs_rms
                self.clip_obs = vn.clip_obs
                self.epsilon = vn.epsilon

    def reset(self, env):
        fixed = residual_base_action(env, self.residual_base) if self.residual_scale > 0 else None
        self.base_action = env.unwrapped.prev_action.copy() if fixed is None else fixed

    def act(self, obs, env=None):
        import numpy as np

        if self.obs_rms is not None:
            obs = np.clip((obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon),
                          -self.clip_obs, self.clip_obs)
        action, _ = self.model.predict(obs.astype(np.float32), deterministic=self.deterministic)
        if self.residual_scale > 0:
            return residual_to_env_action(self.base_action, action, self.residual_scale)
        return action


class HoldPolicy:
    """Hold the reset pose: the "do nothing" reference controller."""

    def reset(self, env):
        self.action = env.unwrapped.prev_action.copy()

    def act(self, obs, env=None):
        return self.action


class RandomPolicy:
    def reset(self, env):
        self.space = env.action_space

    def act(self, obs, env=None):
        return self.space.sample()


# --------------------------------------------------------------------------- anti-exploit guard
BASE_ROTATION_JOINTS = ("root_pitch", "root_roll", "root_yaw")


def base_limit_state(u, joint_ids):
    """Return {joint name: limit torque (N*m)} for base rotation joints whose range limit is active.

    A joint range limit pushing back is support that does not come from the fingertips.
    """
    import mujoco

    d = u.data
    out = {}
    for name, jid in joint_ids.items():
        tau = 0.0
        for k in range(d.nefc):
            if d.efc_type[k] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT and d.efc_id[k] == jid:
                tau += float(d.efc_force[k])
        if tau != 0.0:
            out[name] = tau
    return out


def base_joint_ids(u):
    import mujoco

    m = u.model
    return {j: m.joint(j).id for j in BASE_ROTATION_JOINTS
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0 and m.jnt_limited[m.joint(j).id]}


# Tilt (rad) at which the guard treats the hand as fallen: the old base joint ranges (v1/v2), so the
# training signal on v3/v4 (no base limits) matches the base-limit termination on v1/v2. No yaw:
# turning is not a fall.
BASE_TILT_LIMITS = {"root_pitch": 1.2, "root_roll": 0.8}


def base_tilt_adrs(u):
    """{joint name: (qpos address, tilt limit)} for base hinges that have no range limit."""
    import mujoco

    m = u.model
    out = {}
    for j, lim in BASE_TILT_LIMITS.items():
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0 and not m.jnt_limited[m.joint(j).id]:
            out[j] = (int(m.jnt_qposadr[m.joint(j).id]), lim)
    return out


def base_tilted(u, adrs):
    """True when any base hinge in adrs is at or past its tilt limit."""
    return any(abs(float(u.data.qpos[a])) >= lim for a, lim in adrs.values())


class GuardedEnv:
    """Env factory for SB3's make_vec_env(env_id=GuardedEnv(...)): gym.make + BaseLimitGuard.

    Passing this as env_id (not wrapper_class) puts the guard INSIDE SB3's Monitor, so Monitor
    sees guard terminations. With wrapper_class the guard sat outside Monitor: episodes ended by
    the guard were never recorded, rollout/ep_len_mean ignored them, and EvalCallback waited
    forever for Monitor episodes (training hung at the first evaluation). A top-level class so it
    pickles into SubprocVecEnv workers.
    """

    def __init__(self, env_id, residual_scale=0.0, residual_base="reset", **guard_kwargs):
        self.env_id, self.residual_scale, self.guard_kwargs = env_id, float(residual_scale), guard_kwargs
        self.residual_base = residual_base

    def __call__(self, **env_kwargs):
        env = make_env(self.env_id, {k: v for k, v in env_kwargs.items() if k != "max_episode_steps"},
                       max_episode_steps=env_kwargs.get("max_episode_steps"))
        if self.residual_scale > 0:
            # inside the guard, which sees the real env step
            env = ResidualAction(env, self.residual_scale, self.residual_base)
        return BaseLimitGuard(env, **self.guard_kwargs)


def _guard_class():
    import gymnasium as gym

    class _BaseLimitGuard(gym.Wrapper):
        """Training-side rules: no leaning on a base joint limit, no palm drag, walking rules R1-R3.

        mode="terminate": the episode ends (terminated=True) the first step a base rotation joint
            (root_pitch / root_roll / root_yaw) presses on its range limit, so leaning on the limit
            can never pay, or (v3/v4, no base limits) the base tilts past BASE_TILT_LIMITS, the old
            ranges. "penalty": reward -= penalty per step on the limit / past the tilt instead.
            "off": no rule.
        palm_drag=True: also end the episode when the env reports palm_dragging (same failure
            definition as scripts/run_3d.py).
        flight / nontip ("terminate" | "off"): R1 / R3 of GaitTracker end the episode.
        alternation ("penalty" | "terminate" | "off"): R2; "penalty" subtracts alternation_penalty per
            same-finger repeat (default while learning; switch to "terminate" once the policy alternates).
        forward_speed_cap (m/s, 0 = off): forward reward is capped at this speed; overspeed="penalty"
            also subtracts the excess once more, so speed above the cap is a net loss.
        slip_penalty: R4, reward -= slip_penalty x (sum of fingertip sliding speeds, m/s) per step.
        recontact_penalty: R5, reward -= recontact_penalty per short re-contact.
        slip_excess_penalty / slip_excess_threshold (m/s): R4 hinge, reward -= slip_excess_penalty x
            sum over tips of max(0, sliding speed - threshold) per step, on top of slip_penalty. The
            linear slip_penalty stopped reducing in-contact sliding at ~1.4 cm/s (R4 limit 1 cm/s).
        stance_penalty / stance_window (control steps): R6, after the first stance_window steps,
            reward -= stance_penalty x max(0, m - s) / m per step, where s = smallest fingertip share of
            the fingertip floor load over the last stance_window steps and m = stance_min_share(n).
            Standing on one finger costs the full stance_penalty (2026-12-09: all v3 policies did).
        flight_tol (control steps, None = FLIGHT_TOL) / flight_penalty: R1 ends the episode after more
            than flight_tol steps with no walking fingertip down; every such step costs flight_penalty.
            With FLIGHT_TOL 0 a from-scratch policy's exploration noise lifts both tips for one step
            within 1-3 steps of reset (2026-12-09), so early stages use flight_tol 1 plus the penalty.
        stall_penalty / stall_speed (m/s) / stall_window (control steps): after the first stall_window
            steps of an episode, reward -= stall_penalty whenever the mean forward speed over the last
            stall_window steps is below stall_speed. With stall_penalty = alive_bonus, standing still
            earns nothing, so it cannot out-earn a walk that still slides (2026-12-09: under
            slip_penalty 30 standing earned +0.97 per step and walking +0.09 / -0.45, and the
            tactile walk collapsed into standing).
        Adds info["base_limit"] (bool), info["base_limit_torque"] (N*m), info["base_tilt"] (bool),
        gait fields and info["guard_end"] (None, "base_limit", "tilt", "palm_drag", "flight",
        "non_tip" or "alternation").
        Evaluation does NOT use this wrapper; it measures the same rules as metrics instead.
        """

        def __init__(self, env, mode="terminate", penalty=1.0, palm_drag=True, flight="terminate",
                     nontip="terminate", alternation="penalty", alternation_penalty=1.0, forward_speed_cap=0.0,
                     overspeed="cap", slip_penalty=0.0, recontact_penalty=0.0, stall_penalty=0.0,
                     stall_speed=0.01, stall_window=50, slip_excess_penalty=0.0, slip_excess_threshold=0.008,
                     stance_penalty=0.0, stance_window=50, flight_tol=None, flight_penalty=0.0):
            super().__init__(env)
            for name, val, ok in (("mode", mode, ("terminate", "penalty", "off")),
                                  ("flight", flight, ("terminate", "off")), ("nontip", nontip, ("terminate", "off")),
                                  ("alternation", alternation, ("terminate", "penalty", "off"))):
                if val not in ok:
                    raise ValueError(f"unknown {name} mode {val!r}")
            self.mode, self.penalty, self.palm_drag = mode, float(penalty), bool(palm_drag)
            self.flight, self.nontip = flight, nontip
            self.alternation, self.alternation_penalty = alternation, float(alternation_penalty)
            self.forward_speed_cap = float(forward_speed_cap)
            if overspeed not in ("cap", "penalty"):
                raise ValueError(f"unknown overspeed mode {overspeed!r}")
            self.overspeed = overspeed
            self.slip_penalty, self.recontact_penalty = float(slip_penalty), float(recontact_penalty)
            self.stall_penalty, self.stall_speed = float(stall_penalty), float(stall_speed)
            self.stall_window = int(stall_window)
            self.slip_excess_penalty = float(slip_excess_penalty)
            self.slip_excess_threshold = float(slip_excess_threshold)
            self.vx_hist = []
            self.stance_penalty, self.stance_window = float(stance_penalty), int(stance_window)
            self.force_hist = []
            # R1 in training: end the episode after more than flight_tol no-contact steps (None = FLIGHT_TOL,
            # the eval rule) and charge flight_penalty for every no-contact step
            self.flight_tol = FLIGHT_TOL if flight_tol is None else int(flight_tol)
            self.flight_penalty = float(flight_penalty)
            self.joint_ids = base_joint_ids(env.unwrapped)
            self.tilt_adrs = base_tilt_adrs(env.unwrapped)  # v3/v4: no base limits, so check the angle
            self.gait = GaitTracker(env.unwrapped)
            self.stance_min = stance_min_share(len(self.gait.walk_bodies))

        def reset(self, **kwargs):
            out = self.env.reset(**kwargs)
            self.gait.reset()
            self.vx_hist = []
            self.force_hist = []
            return out

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            # Speed cap: forward reward stops growing above forward_speed_cap (m/s), so a sprint or a
            # lunge never pays more than walking at the cap. Removes the excess the env added.
            vx = float(info.get("x_velocity", 0.0))
            info["forward_capped"] = bool(self.forward_speed_cap > 0 and vx > self.forward_speed_cap)
            if info["forward_capped"]:
                excess = float(self.env.unwrapped.forward_reward_weight) * (vx - self.forward_speed_cap)
                # "cap": excess earns nothing; "penalty": excess also costs as much as it would have earned
                reward -= excess * (2.0 if self.overspeed == "penalty" else 1.0)
            lim = base_limit_state(self.env.unwrapped, self.joint_ids)
            on_limit = bool(lim)
            info["base_limit"] = on_limit
            info["base_limit_torque"] = float(sum(abs(t) for t in lim.values()))
            tilted = base_tilted(self.env.unwrapped, self.tilt_adrs)
            info["base_tilt"] = tilted
            info["guard_end"] = None
            if self.mode != "off" and (on_limit or tilted):
                if self.mode == "terminate":
                    terminated = True
                    info["guard_end"] = "base_limit" if on_limit else "tilt"
                else:
                    reward -= self.penalty
            if self.mode != "off" and self.palm_drag and info.get("palm_dragging", 0) and not terminated:
                terminated = True
                info["guard_end"] = "palm_drag"
            g = self.gait.update()
            info["gait_flight_run"], info["gait_steps"] = g["flight_run"], len(g["steps"])
            info["gait_repeat"], info["gait_nontip"] = g["repeat"], g["nontip"]
            info["gait_slip_speed"] = float(sum(g["slip_speed"]))
            info["gait_short_recontacts"] = g["short_recontacts"]
            reward -= self.slip_penalty * info["gait_slip_speed"]                 # R4 (m/s summed over tips)
            reward -= self.recontact_penalty * g["short_recontacts"]               # R5
            if self.slip_excess_penalty > 0:                                       # R4 hinge: slip above the limit
                excess = sum(max(0.0, v - self.slip_excess_threshold) for v in g["slip_speed"])
                info["gait_slip_excess"] = excess
                reward -= self.slip_excess_penalty * excess
            info["stance_share"] = None
            if self.stance_penalty > 0:                                            # R6 balanced stance
                self.force_hist.append(g["tip_force"])
                if len(self.force_hist) > self.stance_window:
                    self.force_hist.pop(0)
                    tot = [sum(col) for col in zip(*self.force_hist)]
                    share = min(tot) / sum(tot) if sum(tot) > 0 else 0.0
                    info["stance_share"] = share
                    reward -= self.stance_penalty * max(0.0, self.stance_min - share) / self.stance_min
            info["stalled"] = False
            if self.stall_penalty > 0:                                             # no standing still
                self.vx_hist.append(vx)
                if len(self.vx_hist) > self.stall_window:
                    self.vx_hist.pop(0)
                    info["stalled"] = sum(self.vx_hist) / self.stall_window < self.stall_speed
                    if info["stalled"]:
                        reward -= self.stall_penalty
            if g["flight_run"] > 0:                                                # R1 penalty per gap step
                reward -= self.flight_penalty
            if self.flight == "terminate" and g["flight_run"] > self.flight_tol and not terminated:  # R1
                terminated = True
                info["guard_end"] = "flight"
            if self.nontip == "terminate" and g["nontip"] and not terminated:      # R3
                terminated = True
                info["guard_end"] = "non_tip"
            if g["repeat"] and self.alternation != "off":                          # R2
                if self.alternation == "terminate" and not terminated:
                    terminated = True
                    info["guard_end"] = "alternation"
                elif self.alternation == "penalty":
                    reward -= self.alternation_penalty
            return obs, reward, terminated, truncated, info

    return _BaseLimitGuard


def BaseLimitGuard(env, **kw):  # noqa: N802  (class built lazily so importing rl_common needs no gymnasium)
    return _guard_class()(env, **kw)


# --------------------------------------------------------------------------- residual actions
# Joint targets (rad) of the planar stand keyframe before the 2026-12-07 env change ([ENV] PR #7:
# WalkingHand-v3 moved the keyframe to the pose stand_test_v1_residual had learned). Every planar
# residual run before that was trained around this base, so pinning it keeps a trained policy's
# action meaning unchanged on v3. Order: index, middle, ring x (abd, mcp, pip); the ring entries do
# not matter in 2F (the env locks the ring to its curl pose every step).
V1_STAND_CTRL = (-0.0727, 0.7260, 0.0632, -0.1129, 0.9953, 0.1237, -0.1500, 0.9500, 0.1000)
RESIDUAL_BASES = ("reset", "v1_stand")


def residual_base_action(env, spec):
    """Residual base in env action units ([-1, 1]) for spec, or None for "reset" (use the reset pose)."""
    import numpy as np

    if spec in (None, "reset"):
        return None
    if spec != "v1_stand":
        raise ValueError(f"unknown residual base {spec!r}; expected one of {RESIDUAL_BASES}")
    u = env.unwrapped
    if u.base_mode != "planar":
        raise ValueError("residual base v1_stand is the planar stand pose; use 'reset' for spatial/free bases")
    ctrl = np.clip(np.asarray(V1_STAND_CTRL, dtype=float), u.ctrl_lo, u.ctrl_hi)
    for i, val in u._lock_targets().items():  # same locks the env applies at reset
        ctrl[i] = val
    return 2.0 * (ctrl - u.ctrl_lo) / (u.ctrl_hi - u.ctrl_lo) - 1.0


def run_residual_base(cfg):
    """Residual base a saved run was trained with.

    Runs from before residual_base existed have no key: they used the reset pose, which on the
    planar env was the old keyframe, i.e. "v1_stand" when evaluated or continued on v3.
    """
    if float(cfg.get("residual_scale", 0.0) or 0.0) <= 0:
        return "reset"
    if cfg.get("residual_base"):
        return cfg["residual_base"]
    mode = cfg.get("env_kwargs", {}).get("base_mode") or ("planar" if env_family(cfg["env_id"])[1] == 3 else "spatial")
    return "v1_stand" if mode == "planar" else "reset"


# Env ids before [ENV] PR #7 now alias the fixed envs: v0/v1 -> v3 (planar), v2 -> v4 (spatial).
_ENV_SUCCESSOR = {0: 3, 1: 3, 2: 4}


def env_family(env_id):
    """("WalkingHand", 3) for WalkingHand-v1 / -v3: name and current version, with old ids mapped forward."""
    name, _, ver = env_id.rpartition("-v")
    v = int(ver)
    return name, _ENV_SUCCESSOR.get(v, v)


def residual_to_env_action(base, residual, scale):
    """env action = clip(base + scale * clip(residual, -1, 1), -1, 1)."""
    import numpy as np

    return np.clip(np.asarray(base) + scale * np.clip(np.asarray(residual, dtype=float), -1.0, 1.0), -1.0, 1.0)


def _residual_class():
    import gymnasium as gym

    class _ResidualAction(gym.Wrapper):
        """Policy outputs a correction around the stand pose instead of absolute joint targets.

        env action = clip(stand + scale * policy action, -1, 1), where "stand" is the env's action at
        reset (env.unwrapped.prev_action, the stand keyframe). Zero policy output holds the stand
        pose. Without this, zero maps to the middle of every joint range, so an untrained policy
        lifts both fingertips on its first step and the walking rules end the episode at once
        (stand test 2026-12-07: 2.8 steps per episode at the start).
        The action space and limits seen by the env are unchanged (9-D targets in [-1, 1]); this is
        the policy's parameterization, applied identically to pure and tactile RL and recorded in
        config.json. Same idea as scripts/train_residual_ppo.py (residual around Stand3D).
        """

        def __init__(self, env, scale, base="reset"):
            super().__init__(env)
            self.scale = float(scale)
            self.fixed_base = residual_base_action(env, base)  # None: the reset pose of each episode
            self.base = None

        def reset(self, **kwargs):
            out = self.env.reset(**kwargs)
            self.base = (self.env.unwrapped.prev_action.copy() if self.fixed_base is None
                         else self.fixed_base.copy())
            return out

        def step(self, action):
            return self.env.step(residual_to_env_action(self.base, action, self.scale))

    return _ResidualAction


def ResidualAction(env, scale, base="reset"):  # noqa: N802
    """base: "reset" (the env's pose at reset) or "v1_stand" (the pre-v3 planar keyframe, V1_STAND_CTRL)."""
    return _residual_class()(env, scale, base)


# --------------------------------------------------------------------------- walking rules (R1-R3)
CONTACT_N = 1e-3      # N; a body touches the floor when its floor contacts carry more normal force than this
FLIGHT_TOL = 0        # R1: allowed control steps with no walking fingertip on the floor. Was 1 (numerical chatter)
                      # until 2026-12-09: every v3 policy then hopped through 23-84 one-step gaps per 30 s.
MIN_SWING = 3         # R2: control steps (0.06 s) a fingertip must be off the floor before a new contact counts as a step
STANCE_SHARE = 0.6    # R6: each walking fingertip carries >= STANCE_SHARE / n_fingers of the fingertip floor load
                      # (2 fingers: 30%). 2026-12-09: every v3 policy stood on one finger (index 3-10% of the load).


def stance_min_share(n_fingers):
    """R6 threshold: smallest share of the fingertip load one walking fingertip must carry."""
    return STANCE_SHARE / max(int(n_fingers), 1)


class GaitTracker:
    """Per-step walking-rule bookkeeping; the single definition used by BaseLimitGuard and eval_policy.py.

    Walking (agreed 2026-12-06):
      R1 no flight: at least one walking fingertip on the floor; a gap of more than FLIGHT_TOL control
         steps with none is a flight.
      R2 alternation: a step = a walking fingertip touching down after >= MIN_SWING steps off the floor;
         the same finger may not take two steps in a row.
      R3 fingertips only: no other part of the hand carries floor load (> CONTACT_N).
      R4 no sliding: a fingertip in contact should not slide; slip_speed = horizontal speed of the
         point on the distal link at its strongest floor contact (rolling gives 0).
      R5 no tapping: a fingertip that leaves the floor must stay off >= MIN_SWING steps; touching
         down again sooner is a short re-contact (high-frequency tapping / vibration).
      R6 balanced stance (added 2026-12-09): every walking fingertip carries at least
         stance_min_share(n) of the fingertip floor load (force x time); no standing on one finger
         while the other only dabs. update() returns tip_force (N per tip) for this.
    "Walking fingertips" are the distal links of the first n_fingers fingers (index, middle[, ring]);
    a curled finger touching the floor counts as non-fingertip contact.
    """

    def __init__(self, u):
        import numpy as np

        m = u.model
        self.u = u
        sites = list(u.tip_sites[: int(getattr(u, "n_fingers", len(u.tip_sites)))])
        self.walk_bodies = [int(m.site_bodyid[i]) for i in sites]
        self.names = [m.site(int(i)).name.replace("_tip", "") for i in sites]
        self.floor = int(u.floor_geom)
        self.jacp = np.zeros((3, m.nv))
        self.reset()

    def reset(self):
        self.off = [0] * len(self.walk_bodies)
        self.flight_run = 0
        self.last_step = None

    def update(self):
        """Call once per control step after env.step. Returns a dict describing this step."""
        import mujoco
        import numpy as np

        m, d = self.u.model, self.u.data
        f6 = np.zeros(6)
        tip_force = [0.0] * len(self.walk_bodies)
        strongest = {}
        other, total = 0.0, 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if self.floor not in (c.geom1, c.geom2):
                continue
            g = c.geom2 if c.geom1 == self.floor else c.geom1
            mujoco.mj_contactForce(m, d, i, f6)
            fn = max(float(f6[0]), 0.0)
            total += fn
            b = int(m.geom_bodyid[g])
            if b in self.walk_bodies:
                k = self.walk_bodies.index(b)
                tip_force[k] += fn
                if fn > strongest.get(k, (0.0, None))[0]:
                    strongest[k] = (fn, c.pos.copy())
            else:
                other += fn
        on = [f > CONTACT_N for f in tip_force]
        slip = [0.0] * len(self.walk_bodies)  # R4: per tip, sliding speed at its strongest contact
        for k, (fmax, pos) in strongest.items():
            if fmax > CONTACT_N:
                mujoco.mj_jac(m, d, self.jacp, None, pos, self.walk_bodies[k])
                v = self.jacp @ d.qvel
                slip[k] = float(np.hypot(v[0], v[1]))
        self.flight_run = 0 if any(on) else self.flight_run + 1
        steps, repeat, recontacts = [], False, 0
        for k, is_on in enumerate(on):
            if is_on:
                if self.off[k] >= MIN_SWING:
                    steps.append(k)
                    repeat = repeat or (self.last_step == k)
                    self.last_step = k
                elif self.off[k] > 0:
                    recontacts += 1  # R5: back down after fewer than MIN_SWING steps off
                self.off[k] = 0
            else:
                self.off[k] += 1
        return {"on": on, "flight_run": self.flight_run, "flight": self.flight_run > FLIGHT_TOL,
                "steps": steps, "repeat": repeat, "nontip_force": other, "total_force": total,
                "nontip": other > CONTACT_N, "slip_speed": slip, "short_recontacts": recontacts,
                "tip_force": tip_force}
