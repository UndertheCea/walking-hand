"""Evaluate a controller on fixed test conditions and write CSVs, plots and videos.

Works for a trained PPO run or any Python controller, so all three controllers
(baseline, pure RL, tactile RL) are measured by the same code.

Examples (run from the repo root):

    # a PPO run: env id and env settings come from runs/<name>/config.json
    python scripts/eval_policy.py --run runs/WalkingHand-v1_s0_20261119-080000

    # quick look: 5 episodes, nominal condition only, 2 videos
    python scripts/eval_policy.py --run runs/<name> --conditions nominal --episodes 5 --video 2

    # reference controllers (no training needed)
    python scripts/eval_policy.py --controller hold --env WalkingHand-v3
    python scripts/eval_policy.py --controller random --env WalkingHand-v3

    # any Python controller: module:factory, factory(env) returns an object with
    # reset(env) and act(obs, env) -> action in [-1, 1]^9 (or is callable as policy(obs))
    python scripts/eval_policy.py --controller my_module:make_controller --env WalkingHand-v3

    # walk baselines: strategy + plane + loop, e.g. tip2d_cl / com3d_ol
    python scripts/eval_policy.py --controller tip2d_cl --env WalkingHand-v3
    python scripts/eval_policy.py --controller com2d_cl --env WalkingHand-v3

Conditions (--conditions, default: all three):
    nominal    scene friction, no pushes
    friction   floor friction in FRICTIONS, including values outside the training range
    push       pushes of fixed magnitude PUSHES (N) every 3-5 s for 0.1 s, nominal friction

Metrics (METRICS_VERSION 10; definitions also in roadmap.md, Phase 4):
    fall           episode terminated by the env; end_reason says which rule
                   (upright = palm tilted past min_upright, palm_height = palm below min_palm_height)
    distance       forward x travel of the base over the episode (m); speed = distance / duration
    tip slip       per fingertip, horizontal speed of the point on the distal body at its floor
                   contact, integrated over control steps while that contact's normal force
                   > 1 mN. Rolling gives zero; light grazing is ignored. slip_per_m_walked =
                   total slip / distance. (Version 1 used fingertip-site displacement, which also
                   counted rolling.)
    contact_frac   share of steps with touch force > 1 mN, per fingertip
    base limit     share of steps on which a base rotation joint (root_pitch / root_roll /
                   root_yaw) presses on its range limit, and the mean limit torque (N*m per step).
                   Leaning on a limit is support that does not come from the fingertips; a
                   controller that really balances on its fingertips should be near 0.
    walking rules  (rl_common.GaitTracker, the same code as the training guard; contact = floor normal
                   force > 1 mN on a body)
                   R1 no flight: flight_violations = control steps that start a gap with no
                      walking fingertip on the floor (any gap, even 1 step); no_tip_contact_frac,
                      max_flight_s
                   R2 alternation: a step = a walking fingertip touching down after >= 3 steps
                      (0.06 s) off; alternation_repeat_frac = share of consecutive steps by the
                      same finger; steps_per_s
                   R3 fingertips only: nontip_load_frac / nontip_steps_frac = floor load on any
                      other part (including a curled, non-walking finger)
                   R4 no sliding: r4_ok = slip_speed_in_contact_mps <= 1 cm/s
                   R5 no tapping: short_recontacts_per_s = fingertip re-contacts after < 0.06 s
                      off the floor; r5_ok = at most 0.1 per s (an occasional bounce passes,
                      systematic tapping does not)
                   R6 balanced stance: tip_load_share_<finger> = share of the fingertip floor
                      load (force x time); r6_ok = min_tip_load_share >= 0.6 / n walking fingers
                      (2 fingers: 30%)
                   walk_rules_ok = r1_ok .. r6_ok all true for the whole episode
    push recovery  pushes every 3-5 s so 2 s windows never overlap; on a planar base pushes are
                   along +/-x (--push-axis auto). Per push: survived = no termination within
                   2 s after it ends (main metric); peak palm-height / upright drop in that
                   window vs the second before the push. Summary: excess drop = mean drop over
                   SURVIVED pushes minus the same drop measured on no-push windows of the nominal condition
                   (the gait's own oscillation). Needs nominal results in the same folder.
                   Excess is a relative severity measure for comparing controllers, not the
                   absolute deflection: a dip near a gait crest barely lowers the window minimum
                   (synthetic check: a 5 mm dip reads as about +2 mm; no push reads as about 0).

Metrics changelog (bump METRICS_VERSION on any change; results of different versions never merge):
    v1  2026-11-19  first version (slip from fingertip-site displacement; speed-based recovery
                    time; pushes every 1-3 s in random horizontal directions)
    v2  2026-12-05  tip slip = contact-point tangential speed while normal force > 1 mN
                    (v1 counted finger rolling as slip)
    v3  2026-12-05  push condition: pushes every 3-5 s; +/-x on planar bases; posture-based
                    recovery time replaced speed-based (speed of slow gaits is ~0 and oscillates)
    v4  2026-12-06  recovery time removed (0 s at every force for Walk2D: posture changes from
                    pushes <= 0.8 N stay inside the gait's own oscillation); added excess drop
                    over nominal no-push windows. Push survival unchanged.
    v5  2026-12-06  excess drop averaged over survived pushes only (in v4 the two Walk2D falls
                    at 1.0-1.2 N, ~7 cm drops each, made up the whole +4.6 mm excess; the 29
                    survived pushes had +0.6-0.7 mm)
    v6  2026-12-06  added base-limit support (base_limit_frac, base_limit_torque_mean_Nm, per
                    joint): Walk2D / Walk3D and the hold pose rest on the root_pitch limit
                    (+1.2 rad) 76-99% of the time with 57-107 mN*m
    v7  2026-12-06  added walking rules R1-R3 (flight, alternation, fingertips only) and
                    walk_rules_ok. Walk2D: 184 flights of 1-4 steps, 84% same-finger repeats
                    (index planted and dragged, middle taps); Walk3D: 39% repeats; the first PPO
                    run hopped on the middle finger (62% no fingertip contact, 98% repeats)
    v8  2026-12-07  added R4 (no sliding: mean contact sliding speed <= 1 cm/s) and R5 (no
                    re-contact after < 0.06 s off) to walk_rules_ok, plus r1_ok..r5_ok and
                    short_recontacts_per_s. The stage-2 walk policy passed R1-R3 while skating:
                    synchronous high-frequency tapping, 1.3 m slip per m, 1995 short re-contacts
    v9  2026-12-07  R5 tolerance: r5_ok when short re-contacts <= 0.1 per s (was: none). The
                    alternating walk policy had 0.016-0.25 per s (single bounces); the skating
                    policy 33 per s
    v10 2026-12-09  R1 strict: any control step with no walking fingertip on the floor is a
                    flight (was: gaps of 2+ steps). Added R6 balanced stance (min_tip_load_share,
                    r6_ok) to walk_rules_ok. Every v3 8r4b policy passed v9 while standing on one
                    finger (other finger 3-10% of the load) with 23-84 one-step hops per 30 s

Every condition value uses the same episode seeds (--seed-base + 0..N-1), so
controllers are compared on identical initial states and push timings.

Outputs in --out (default: <run>/eval or runs/eval_<controller>):
    episodes.csv    one row per episode with every metric
    summary.csv     mean / std / 95% CI per condition value
    pushes.csv      one row per push (recovery analysis)
    eval_config.json
    *.png           plots;  videos/*.mp4 if --video
"""
from __future__ import annotations

import argparse
import csv
import importlib
import sys
import math
import time
from pathlib import Path

import rl_common  # noqa: F401  (puts the repo root on sys.path; must come first)
from rl_common import (FLIGHT_TOL, MIN_SWING, REPO_ROOT, GaitTracker, stance_min_share, HoldPolicy, PPOPolicy, RandomPolicy,
                       base_joint_ids, base_limit_state, find_model, json_ready, load_json, make_env, provenance,
                       run_residual_base, save_json)

FRICTIONS = [0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
PUSHES = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
LEGACY_TIP_SITES = ["index_tip", "middle_tip"]  # envs older than v2 code (no env.tip_sites)
# Env arguments that evaluation sets itself; a run's training randomization is removed.
EVAL_OWNED = {"friction_range", "push_force_range", "push_axis", "push_interval_range", "render_mode"}

# Recovery after a push
RECOVERY_WINDOW_S = 2.0      # must not fall within this long after the push ends
PUSH_INTERVAL_S = (3.0, 5.0) # push condition: time between pushes, longer than push + window so windows never overlap
PRE_PUSH_WINDOW_S = 1.0      # posture reference: mean palm height and upright over this long before the push
NOMINAL_WINDOW_STRIDE_S = 0.5  # stride of the matching no-push windows used as the drop baseline
CONTACT_THRESHOLD = 1e-3     # N; a fingertip counts as in contact above this force (touch and slip alike)
SLIP_SPEED_MAX = 0.01        # m/s; R4 passes when the mean sliding speed of fingertips in contact is at most this
RECONTACT_RATE_MAX = 0.1     # per s; R5 passes at or below this rate of short re-contacts (an occasional bounce)
METRICS_VERSION = 10        # bump whenever a metric definition changes; results of different versions never merge


# --------------------------------------------------------------------------- controllers
def build_controller(args):
    """Return (controller, env_id, base_env_kwargs, label)."""
    if args.run:
        run = Path(args.run)
        cfg = load_json(run / "config.json")
        model_path, vn_path = find_model(run, args.model)
        if not model_path.exists():
            raise SystemExit(f"model not found: {model_path}")
        if vn_path is None:
            print("WARNING: no vecnormalize.pkl found; running the policy on raw observations.")
        ctrl = PPOPolicy(model_path, vn_path, deterministic=not args.stochastic,
                         residual_scale=float(cfg.get("residual_scale", 0.0) or 0.0),
                         residual_base=run_residual_base(cfg))
        env_id = args.env or cfg["env_id"]
        if args.env and args.env != cfg["env_id"]:
            print(f"WARNING: evaluating on {args.env} but the policy was trained on {cfg['env_id']}.")
        return ctrl, env_id, dict(cfg.get("env_kwargs", {})), f"ppo:{run.name}:{model_path.stem}"
    if not args.env:
        raise SystemExit("--env is required with --controller")
    name = args.controller
    if name == "hold":
        return HoldPolicy(), args.env, {}, "hold"
    if name == "random":
        return RandomPolicy(), args.env, {}, "random"
    if name in BASELINES:
        factory, tuned_env = BASELINES[name]
        if args.env != tuned_env:
            print(f"WARNING: {name} was tuned on {tuned_env}; evaluating on {args.env}.")
        return _FactoryController(factory), args.env, {}, name
    if ":" not in name:
        raise SystemExit(f"--controller must be hold, random, {', '.join(BASELINES)} or module:factory")
    mod, fn = name.split(":", 1)
    factory = getattr(importlib.import_module(mod), fn)
    return _FactoryController(factory), args.env, {}, name


def _import_script(name):
    """Import scripts/run_2d.py or run_3d.py so their tuned controller settings are reused as-is."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module(name)


def _tip2d_cl(env):
    return _import_script("run_2d").walk_make_walker(env, loop="cl", strategy="tip")


def _tip2d_ol(env):
    return _import_script("run_2d").walk_make_walker(env, loop="ol", strategy="tip")


def _com2d_cl(env):
    return _import_script("run_2d").walk_make_walker(env, loop="cl", strategy="com")


def _com2d_ol(env):
    return _import_script("run_2d").walk_make_walker(env, loop="ol", strategy="com")


def _cp2d_cl(env):
    return _import_script("run_2d").walk_make_walker(env, loop="cl", strategy="cp")


def _cp2d_ol(env):
    return _import_script("run_2d").walk_make_walker(env, loop="ol", strategy="cp")


def _wbc2d_cl(env):
    return _import_script("run_2d").walk_make_walker(env, loop="cl", strategy="wbc")


def _wbc2d_ol(env):
    return _import_script("run_2d").walk_make_walker(env, loop="ol", strategy="wbc")


def _force2d_cl(env):
    return _import_script("run_2d").walk_make_walker(env, loop="cl", strategy="force")


def _force2d_ol(env):
    return _import_script("run_2d").walk_make_walker(env, loop="ol", strategy="force")


# Planar tuned baselines vs PPO. Name = strategy + 2d + loop.
BASELINES = {
    "tip2d_cl": (_tip2d_cl, "WalkingHand-v3"),
    "tip2d_ol": (_tip2d_ol, "WalkingHand-v3"),
    "com2d_cl": (_com2d_cl, "WalkingHand-v3"),
    "com2d_ol": (_com2d_ol, "WalkingHand-v3"),
    "cp2d_cl": (_cp2d_cl, "WalkingHand-v3"),
    "cp2d_ol": (_cp2d_ol, "WalkingHand-v3"),
    "wbc2d_cl": (_wbc2d_cl, "WalkingHand-v3"),
    "wbc2d_ol": (_wbc2d_ol, "WalkingHand-v3"),
    "force2d_cl": (_force2d_cl, "WalkingHand-v3"),
    "force2d_ol": (_force2d_ol, "WalkingHand-v3"),
}


class _FactoryController:
    """Adapter for factory controllers; the factory is called with the env at each reset.

    The object it returns may expose act(obs, env), act(obs), or be callable as
    policy(obs) (the style used by walking_hand.baseline); reset() / reset(env) is optional.
    """

    def __init__(self, factory):
        self.factory = factory
        self.inner = None

    def reset(self, env):
        self.inner = self.factory(env)
        if hasattr(self.inner, "reset"):
            try:
                self.inner.reset(env)
            except TypeError:
                self.inner.reset()
        if hasattr(self.inner, "act"):
            import inspect

            n = len(inspect.signature(self.inner.act).parameters)
            self._call = (lambda o, e: self.inner.act(o, e)) if n >= 2 else (lambda o, e: self.inner.act(o))
        elif callable(self.inner):
            self._call = lambda o, e: self.inner(o)
        else:
            raise TypeError("controller must have act() or be callable")

    def act(self, obs, env=None):
        return self._call(obs, env)


# --------------------------------------------------------------------------- video camera
class TrackingCamera:
    """Offscreen renderer whose camera follows the palm, so a walking hand stays in view.

    The env's own render() uses the scene's fixed free camera, and the hand leaves the frame after
    ~15 s of walking. This is eval tooling only: it renders the same model and data, the env is
    unchanged. azimuth 90 = side view (the hand walks left to right along +x).
    """

    def __init__(self, width=640, height=480, distance=0.35, azimuth=90.0, elevation=-15.0):
        self.size = (height, width)
        self.distance, self.azimuth, self.elevation = distance, azimuth, elevation
        self.renderer = None
        self.cam = None

    def __call__(self, env):
        import mujoco

        u = env.unwrapped
        if self.renderer is None:
            m = u.model
            m.vis.global_.offwidth = max(m.vis.global_.offwidth, self.size[1])
            m.vis.global_.offheight = max(m.vis.global_.offheight, self.size[0])
            self.renderer = mujoco.Renderer(m, *self.size)
            self.cam = mujoco.MjvCamera()
            self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.cam.trackbodyid = int(u.palm_id)
            self.cam.distance, self.cam.azimuth, self.cam.elevation = self.distance, self.azimuth, self.elevation
        self.renderer.update_scene(u.data, camera=self.cam)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


# --------------------------------------------------------------------------- one episode
def run_episode(env, ctrl, seed, reset_options=None, frames=None, camera=None):
    import numpy as np

    u = env.unwrapped
    m = u.model
    tip_ids = [int(i) for i in getattr(u, "tip_sites", [m.site(s).id for s in LEGACY_TIP_SITES])]
    tip_names = [m.site(i).name.replace("_tip", "") for i in tip_ids]
    tip_bodies = [int(m.site_bodyid[i]) for i in tip_ids]
    floor = getattr(u, "floor_geom", None)
    jacp = np.zeros((3, m.nv))
    limit_joints = base_joint_ids(u)
    limit_steps = {j: 0 for j in limit_joints}
    limit_any, limit_torque = 0, 0.0
    gait = GaitTracker(u)  # walking rules R1-R3, same definition as the training guard
    g_noflight, g_flights, g_maxflight, g_steps, g_repeats, g_nontip_steps = 0, 0, 0, 0, 0, 0
    g_nontip_force, g_total_force = 0.0, 0.0
    g_recontacts = 0
    g_tip_load = np.zeros(len(gait.walk_bodies))

    obs, info = env.reset(seed=seed, options=reset_options or {})
    ctrl.reset(env)
    gait.reset()
    dt = u.dt
    x0 = info["x_position"]
    xs, vs, heights, uprights, pushing, drags = [x0], [], [], [], [], []
    slip = np.zeros(len(tip_ids))
    slip_steps = np.zeros(len(tip_ids))
    contact_steps = np.zeros(len(tip_ids))
    terminated = truncated = False
    grab = camera if camera is not None else (lambda e: e.render())
    if frames is not None:
        frames.append(grab(env))

    while not (terminated or truncated):
        action = ctrl.act(obs, env)
        obs, _, terminated, truncated, info = env.step(action)
        contact = np.asarray(info["touch"])[:len(tip_ids)] > CONTACT_THRESHOLD
        contact_steps += contact
        speeds = tip_slip_speeds(u, tip_bodies, floor, jacp)
        slip += speeds * dt
        slip_steps += speeds > 0
        xs.append(info["x_position"])
        vs.append(info["x_velocity"])
        heights.append(info["palm_height"])
        uprights.append(info["upright"])
        pushing.append(bool(info.get("pushing", False)))
        drags.append(float(info.get("palm_dragging", 0.0)))
        lim = base_limit_state(u, limit_joints)
        for j in lim:
            limit_steps[j] += 1
        limit_any += bool(lim)
        limit_torque += sum(abs(t) for t in lim.values())
        gs = gait.update()
        g_noflight += not any(gs["on"])
        g_flights += gs["flight_run"] == FLIGHT_TOL + 1  # count each flight once, when it exceeds the tolerance
        g_maxflight = max(g_maxflight, gs["flight_run"])
        g_steps += len(gs["steps"])
        g_repeats += gs["repeat"]
        g_nontip_steps += gs["nontip"]
        g_recontacts += gs["short_recontacts"]
        g_tip_load += gs["tip_force"]
        g_nontip_force += gs["nontip_force"]
        g_total_force += gs["total_force"]
        if frames is not None:
            frames.append(grab(env))

    steps = len(vs)
    distance = xs[-1] - x0
    ep = {
        "steps": steps,
        "duration_s": steps * dt,
        "fell": bool(terminated),
        "distance_m": distance,
        "mean_speed_mps": distance / (steps * dt) if steps else 0.0,
        "end_reason": end_reason(u, info, terminated, truncated),
        "mean_palm_height_m": float(np.mean(heights)) if heights else math.nan,
        "min_palm_height_m": float(np.min(heights)) if heights else math.nan,
        "palm_drag_frac": float(np.mean(drags)) if drags else 0.0,
        "base_limit_frac": limit_any / steps if steps else 0.0,
        "base_limit_torque_mean_Nm": limit_torque / steps if steps else 0.0,
        **{f"base_limit_frac_{j}": (limit_steps[j] / steps if steps else 0.0) for j in limit_joints},
        "min_upright": float(np.min(uprights)) if uprights else math.nan,
        # walking rules (R1 no flight, R2 alternation, R3 fingertips only)
        "no_tip_contact_frac": g_noflight / steps if steps else 0.0,
        "flight_violations": g_flights,
        "max_flight_s": g_maxflight * dt,
        "steps_per_s": g_steps / (steps * dt) if steps else 0.0,
        "alternation_repeat_frac": g_repeats / max(g_steps - 1, 1),
        "nontip_steps_frac": g_nontip_steps / steps if steps else 0.0,
        "nontip_load_frac": g_nontip_force / g_total_force if g_total_force else 0.0,
        "short_recontacts_per_s": g_recontacts / (steps * dt) if steps else 0.0,
        "r1_ok": g_flights == 0, "r2_ok": g_repeats == 0, "r3_ok": g_nontip_steps == 0,
        "r4_ok": bool(slip_steps.sum() == 0 or slip.sum() / (slip_steps.sum() * dt) <= SLIP_SPEED_MAX),
        "r5_ok": bool(steps and g_recontacts / (steps * dt) <= RECONTACT_RATE_MAX),
        "slip_total_m": float(slip.sum()),
        "slip_speed_in_contact_mps": (float(slip.sum() / (slip_steps.sum() * dt)) if slip_steps.sum() else 0.0),
        "slip_per_m_walked": float(slip.sum() / distance) if distance > 1e-3 else math.nan,
        **{f"slip_{n}_m": float(slip[k]) for k, n in enumerate(tip_names)},
        **{f"contact_frac_{n}": (float(contact_steps[k] / steps) if steps else 0.0)
           for k, n in enumerate(tip_names)},
        "friction": float(info["friction"]),
    }
    shares = g_tip_load / g_tip_load.sum() if g_tip_load.sum() > 0 else np.zeros_like(g_tip_load)
    for k, n in enumerate(gait.names):
        ep[f"tip_load_share_{n}"] = float(shares[k])
    ep["min_tip_load_share"] = float(shares.min()) if len(shares) else 0.0
    ep["r6_ok"] = bool(ep["min_tip_load_share"] >= stance_min_share(len(gait.walk_bodies)))
    ep["walk_rules_ok"] = all(ep[f"r{i}_ok"] for i in range(1, 7))
    pushes = analyse_pushes(np.array(pushing, dtype=bool), heights, uprights, dt, steps, bool(terminated))
    ep["nominal_window_height_drop_m"], ep["nominal_window_upright_drop"] = nominal_window_drops(
        heights, uprights, dt, int(np.sum(pushing)))
    ep["n_pushes"] = len(pushes)
    ep["push_survival_rate"] = (float(np.mean([p["survived"] for p in pushes])) if pushes else math.nan)
    return ep, pushes


def tip_slip_speeds(u, tip_bodies, floor, jacp):
    """Horizontal sliding speed of each fingertip at its floor contact point (0 when not in contact).

    A fingertip is in contact when a floor contact on its distal body carries more than
    CONTACT_THRESHOLD normal force (the same threshold as contact_frac); with several
    contacts the one with the largest normal force is used.

    Uses the velocity of the point on the fingertip body that coincides with the contact point.
    Rolling without sliding gives zero there, so finger rotation is not counted as slip
    (the old site-displacement method counted it). Sampled once per control step.
    """
    import mujoco
    import numpy as np

    m, d = u.model, u.data
    out = np.zeros(len(tip_bodies))
    if floor is None:
        return out
    f6 = np.zeros(6)
    strongest = {}
    for i in range(d.ncon):
        c = d.contact[i]
        if floor not in (c.geom1, c.geom2):
            continue
        body = int(m.geom_bodyid[c.geom2 if c.geom1 == floor else c.geom1])
        if body not in tip_bodies:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        fn = float(f6[0])  # normal force in the contact frame
        if fn > CONTACT_THRESHOLD and (body not in strongest or fn > strongest[body][0]):
            strongest[body] = (fn, c.pos.copy())  # light grazing (< threshold) is not counted as slip
    for k, body in enumerate(tip_bodies):
        if body in strongest:
            mujoco.mj_jac(m, d, jacp, None, strongest[body][1], body)
            v = jacp @ d.qvel
            out[k] = float(np.hypot(v[0], v[1]))  # floor is the z=0 plane, so xy is tangential
    return out


def end_reason(u, info, terminated, truncated):
    """Why the episode ended, using the env's own termination thresholds.

    "upright" means the palm tilted past min_upright (the hand may still be standing tall);
    "palm_height" means the palm dropped below min_palm_height (a real fall). Several
    reasons are joined with "+".
    """
    if not terminated:
        return "time_limit" if truncated else "running"
    reasons = []
    if info["palm_height"] < getattr(u, "min_palm_height", -math.inf):
        reasons.append("palm_height")
    if info["upright"] < getattr(u, "min_upright", -math.inf):
        reasons.append("upright")
    max_roll = getattr(u, "max_abs_roll", None)
    if max_roll is not None and abs(info.get("roll", 0.0)) > max_roll:
        reasons.append("roll")
    max_pitch = getattr(u, "max_abs_pitch_err", None)
    if max_pitch is not None and abs(info.get("pitch", 0.0)) > max_pitch:
        reasons.append("pitch")
    return "+".join(reasons) or "other"


def _window_drops(h, up, s, e, dt):
    """Drop of palm height / upright inside [s, e + window) relative to the mean over the second before s."""
    pre = max(int(round(PRE_PUSH_WINDOW_S / dt)), 2)
    rec_end = min(e + int(round(RECOVERY_WINDOW_S / dt)), len(h))
    return (float(h[s - pre:s].mean() - h[s:rec_end].min()), float(up[s - pre:s].mean() - up[s:rec_end].min()))


def analyse_pushes(pushing, heights, uprights, dt, steps, fell):
    """One record per push.

    survived: no termination within RECOVERY_WINDOW_S after the push ends (the main metric).
    peak_*_drop: largest fall in palm height / upright from the push start to the end of that
        window, relative to the mean over PRE_PUSH_WINDOW_S before the push. This includes the
        gait's own oscillation; summarize() subtracts the same quantity measured on no-push
        windows of the nominal condition to get the excess caused by the push.
    A push is scored only if its whole window fits before the next push and the episode end
    (unless the hand fell inside it), and there is a full reference second before it.
    """
    import numpy as np

    out = []
    if len(pushing) == 0:
        return out
    h, up = np.asarray(heights), np.asarray(uprights)
    starts = np.flatnonzero(pushing & ~np.concatenate([[False], pushing[:-1]]))
    pre = max(int(round(PRE_PUSH_WINDOW_S / dt)), 2)
    rec = int(round(RECOVERY_WINDOW_S / dt))
    for n, s in enumerate(starts):
        e = s
        while e < len(pushing) and pushing[e]:
            e += 1  # e = first step after the push
        fell_inside = fell and steps <= e + rec
        next_start = starts[n + 1] if n + 1 < len(starts) else None
        if not fell_inside and (e + rec > steps or (next_start is not None and next_start < e + rec)):
            continue  # window cut off by the episode end or the next push: not scored
        if s < pre:
            continue  # no clean reference before the push
        dh, du = _window_drops(h, up, s, e, dt)
        out.append({"push_step": int(s), "push_end_step": int(e), "survived": not fell_inside,
                    "peak_height_drop_m": dh, "peak_upright_drop": du})
    return out


def nominal_window_drops(heights, uprights, dt, push_steps):
    """Mean peak drop over no-push windows of the same length as a push window (gait-only baseline).

    Windows start every NOMINAL_WINDOW_STRIDE_S; returns (nan, nan) if the episode had pushes
    or is too short.
    """
    import numpy as np

    if push_steps:
        return math.nan, math.nan
    h, up = np.asarray(heights), np.asarray(uprights)
    pre = max(int(round(PRE_PUSH_WINDOW_S / dt)), 2)
    span = int(round(RECOVERY_WINDOW_S / dt))
    stride = max(int(round(NOMINAL_WINDOW_STRIDE_S / dt)), 1)
    drops = [_window_drops(h, up, s, s, dt) for s in range(pre, len(h) - span + 1, stride)]
    if not drops:
        return math.nan, math.nan
    d = np.array(drops)
    return float(d[:, 0].mean()), float(d[:, 1].mean())

# --------------------------------------------------------------------------- conditions
def condition_list(names, push_axis="horizontal"):
    conds = []
    for n in names:
        if n == "nominal":
            conds.append(("nominal", None, {}, {}))
        elif n == "friction":
            for f in FRICTIONS:
                conds.append(("friction", f, {}, {"friction": f}))
        elif n == "push":
            for p in PUSHES:
                conds.append(("push", p, {"push_force_range": (p, p), "push_axis": push_axis,
                                          "push_interval_range": PUSH_INTERVAL_S}, {}))
        else:
            raise SystemExit(f"unknown condition {n!r}")
    return conds


def ci95(x):
    import numpy as np

    x = np.asarray([v for v in x if not (isinstance(v, float) and math.isnan(v))], dtype=float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else math.nan), math.nan, math.nan
    return float(x.mean()), float(x.std(ddof=1)), float(1.96 * x.std(ddof=1) / math.sqrt(len(x)))


SUMMARY_METRICS = ["fell", "distance_m", "mean_speed_mps", "slip_total_m", "slip_per_m_walked",
                   "mean_palm_height_m", "min_palm_height_m", "palm_drag_frac", "base_limit_frac",
                   "base_limit_torque_mean_Nm", "push_survival_rate", "walk_rules_ok", "flight_violations",
                   "no_tip_contact_frac", "steps_per_s", "alternation_repeat_frac", "nontip_load_frac",
                   "short_recontacts_per_s", "min_tip_load_share", "r1_ok", "r2_ok", "r3_ok", "r4_ok", "r5_ok",
                   "r6_ok"]
END_REASONS = ["upright", "palm_height", "roll", "pitch", "other"]


def summarize(rows, push_rows):
    nom = [r for r in rows if r["condition"] == "nominal"]
    nh = [r["nominal_window_height_drop_m"] for r in nom
          if not math.isnan(float(r.get("nominal_window_height_drop_m", math.nan)))]
    nu = [r["nominal_window_upright_drop"] for r in nom
          if not math.isnan(float(r.get("nominal_window_upright_drop", math.nan)))]
    nominal_base = (sum(nh) / len(nh) if nh else math.nan, sum(nu) / len(nu) if nu else math.nan)
    if push_rows and not nh:
        print("NOTE: no nominal episodes in this folder, so excess push drops are nan."
              " Run --conditions nominal into the same folder to fill them in.")
    groups = {}
    for r in rows:
        groups.setdefault((r["condition"], r["value"]), []).append(r)
    out = []
    for (cond, val), rs in groups.items():
        s = {"controller": rs[0]["controller"], "condition": cond, "value": val, "episodes": len(rs)}
        for k in SUMMARY_METRICS:
            mean, std, ci = ci95([float(r[k]) for r in rs])
            name = "fall_rate" if k == "fell" else k
            s[f"{name}_mean"], s[f"{name}_std"], s[f"{name}_ci95"] = mean, std, ci
        for reason in END_REASONS:  # share of episodes ended by each termination rule
            s[f"end_{reason}_rate"] = sum(reason in str(r.get("end_reason", "")).split("+") for r in rs) / len(rs)
        prs = [p for p in push_rows if p["condition"] == cond and p["value"] == val]
        if prs:
            s["pushes_scored"] = len(prs)
            s["push_recovery_rate"] = sum(p["survived"] for p in prs) / len(prs)
            # Severity over survived pushes only: falls are already counted by push_recovery_rate,
            # and a fall's ~7 cm drop would otherwise swamp the average.
            ok = [p for p in prs if p["survived"]]
            s["peak_height_drop_m_mean"] = sum(p["peak_height_drop_m"] for p in ok) / len(ok) if ok else math.nan
            s["peak_upright_drop_mean"] = sum(p["peak_upright_drop"] for p in ok) / len(ok) if ok else math.nan
            # Excess over the gait's own oscillation: subtract the nominal no-push window drop.
            base_h, base_u = nominal_base
            s["excess_height_drop_m"] = s["peak_height_drop_m_mean"] - base_h
            s["excess_upright_drop"] = s["peak_upright_drop_mean"] - base_u
        out.append(s)
    return out


def _coerce(v):
    if v in ("True", "False"):
        return v == "True"
    if v == "":
        return v
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() and v.lower() != "nan" else f


def read_rows(path):
    """Read a CSV written by write_csv back into typed rows (bools, numbers, nan)."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: _coerce(v) for k, v in r.items()} for r in csv.DictReader(f)]


def cond_key(condition, value):
    return condition, ("" if value in ("", None) else float(value))


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8")  # e.g. no push lasted long enough to be scored
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plot(summary, out_dir, label):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def series(cond, key):
        rs = sorted([s for s in summary if s["condition"] == cond], key=lambda s: s["value"])
        return ([s["value"] for s in rs], [s[f"{key}_mean"] for s in rs],
                [0 if math.isnan(s[f"{key}_ci95"]) else s[f"{key}_ci95"] for s in rs])

    panels = [("friction", "distance_m", "floor friction", "distance (m)"),
              ("friction", "fall_rate", "floor friction", "fall rate"),
              ("friction", "slip_per_m_walked", "floor friction", "slip per m walked"),
              ("push", "fall_rate", "push force (N)", "fall rate"),
              ("push", "distance_m", "push force (N)", "distance (m)")]
    panels = [p for p in panels if any(s["condition"] == p[0] for s in summary)]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4), squeeze=False)
    for ax, (cond, key, xl, yl) in zip(axes[0], panels):
        x, y, e = series(cond, key)
        ax.errorbar(x, y, yerr=e, marker="o", capsize=3)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if key == "fall_rate":
            ax.set_ylim(-0.05, 1.05)  # fixed scale so 0% and 100% are not auto-zoomed
        ax.grid(alpha=0.3)
    fig.suptitle(label, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "eval_summary.png", dpi=130)
    plt.close(fig)


def save_video(frames, path, fps):
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("imageio not installed; skipping video (pip install imageio[ffmpeg])")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        imageio.mimsave(str(path), frames, fps=fps, macro_block_size=1)
    except Exception as exc:  # noqa: BLE001  (e.g. ffmpeg backend missing); keep the evaluation going
        print(f"WARNING: could not write {path.name}: {exc!r}. Try: pip install imageio[ffmpeg]")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="a train_ppo.py run folder")
    src.add_argument("--controller", help="hold, random, or module:factory")
    ap.add_argument("--env", default=None, help="env id (required with --controller; overrides the run's)")
    ap.add_argument("--model", default="best", help="best, final, or a checkpoint .zip path (with --run)")
    ap.add_argument("--stochastic", action="store_true", help="sample PPO actions instead of the mean")
    ap.add_argument("--conditions", nargs="+", default=["nominal", "friction", "push"])
    ap.add_argument("--episodes", type=int, default=50, help="episodes per condition value")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--max-episode-steps", type=int, default=3000,
                    help="episode length at 50 Hz; 3000 = 60 s, the length run_2d.py / run_3d.py use")
    ap.add_argument("--push-axis", default="auto", choices=["auto", "horizontal", "lateral", "sagittal"],
                    help="direction of the push condition; auto = sagittal (+/-x) on a planar base, where a y push"
                         " does nothing, and horizontal (random xy) otherwise")
    ap.add_argument("--video", type=int, default=0,
                    help="record this many nominal episodes; also one episode per friction and push value")
    ap.add_argument("--camera", default="track", choices=["track", "fixed"],
                    help="video camera: track = follows the palm (side view); fixed = the scene's default camera")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fresh", action="store_true",
                    help="discard results already in the output folder instead of merging with them")
    args = ap.parse_args()

    ctrl, env_id, base_kwargs, label = build_controller(args)
    base_kwargs = {k: v for k, v in base_kwargs.items() if k not in EVAL_OWNED}
    if args.out:
        out_dir = Path(args.out)
    elif args.run:
        out_dir = Path(args.run) / "eval"
    else:
        out_dir = REPO_ROOT / "runs" / f"eval_{label.replace(':', '_').replace('.', '_')}_{env_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.push_axis == "auto":
        probe = make_env(env_id, base_kwargs)
        args.push_axis = "sagittal" if getattr(probe.unwrapped, "base_mode", "") == "planar" else "horizontal"
        probe.close()
    conds = condition_list(args.conditions, args.push_axis)
    seeds = [args.seed_base + i for i in range(args.episodes)]

    # Results in the same folder are merged: condition values run now replace earlier rows for
    # the same values, everything else is kept. Only allowed when the settings match.
    settings = json_ready({
        "controller": label, "env_id": env_id, "env_kwargs": base_kwargs, "episodes": args.episodes,
        "seed_base": args.seed_base, "max_episode_steps": args.max_episode_steps, "push_axis": args.push_axis,
        "stochastic": args.stochastic, "contact_threshold_N": CONTACT_THRESHOLD,
        "metrics_version": METRICS_VERSION, "flight_tol_steps": FLIGHT_TOL, "min_swing_steps": MIN_SWING,
        "slip_speed_max": SLIP_SPEED_MAX, "recontact_rate_max": RECONTACT_RATE_MAX,
        "stance_share": "0.6 / n_fingers",
    })
    kept_rows, kept_push = [], []
    cfg_path = out_dir / "eval_config.json"
    if (out_dir / "episodes.csv").exists() and not args.fresh:
        old = load_json(cfg_path).get("settings") if cfg_path.exists() else None
        if old != settings:
            raise SystemExit(f"{out_dir} holds results with different settings (or from an older version of this"
                             f" script).\n  old: {old}\n  new: {settings}\nUse --out <new folder>, or --fresh to"
                             " replace them.")
        new_keys = {cond_key(c, v) for c, v, _, _ in conds}
        kept_rows = [r for r in read_rows(out_dir / "episodes.csv")
                     if cond_key(r["condition"], r["value"]) not in new_keys]
        kept_push = [r for r in read_rows(out_dir / "pushes.csv")
                     if cond_key(r["condition"], r["value"]) not in new_keys]
        if kept_rows:
            done = sorted({cond_key(r["condition"], r["value"]) for r in kept_rows}, key=str)
            print(f"Merging with {len(kept_rows)} earlier episodes in {out_dir}: {done}")
    rows, push_rows = [], []
    print(f"Evaluating {label} on {env_id}: {len(conds)} condition values x {len(seeds)} episodes"
          f" -> {out_dir}")
    t0 = time.time()
    video_broken = False
    for cond, value, extra_kwargs, reset_opts in conds:
        # nominal: up to --video episodes; friction/push: one clip per condition value
        want_video = args.video > 0 and cond in ("nominal", "friction", "push")
        n_video = args.video if cond == "nominal" else (1 if want_video else 0)
        env = make_env(env_id, {**base_kwargs, **extra_kwargs}, max_episode_steps=args.max_episode_steps)
        venv = None
        if n_video and not video_broken:
            try:
                venv = make_env(env_id, {**base_kwargs, **extra_kwargs}, render_mode="rgb_array",
                                max_episode_steps=args.max_episode_steps)
                venv.reset(seed=0)
                venv.render()  # fail early if offscreen rendering is unavailable
            except Exception as exc:  # noqa: BLE001
                print(f"WARNING: rendering failed ({exc!r}); continuing without videos."
                      " On Windows, clear MUJOCO_GL (set MUJOCO_GL=) and retry.")
                video_broken = True
                venv = None
        if venv is None:
            n_video = 0
        camera = TrackingCamera() if (n_video and args.camera == "track") else None
        for i, seed in enumerate(seeds):
            record = i < n_video
            frames = [] if record else None
            ep, pushes = run_episode(venv if record else env, ctrl, seed, reset_opts, frames,
                                     camera=camera if record else None)
            tag = {"controller": label, "env_id": env_id, "condition": cond,
                   "value": "" if value is None else value, "seed": seed}
            rows.append({**tag, **ep})
            push_rows += [{**tag, **p} for p in pushes]
            if record:
                vname = f"{cond}{'' if value is None else '_' + str(value)}_seed{seed}.mp4"
                save_video(frames, out_dir / "videos" / vname, env.metadata.get("render_fps", 50))
        env.close()
        if venv is not None:
            venv.close()
        rs = [r for r in rows if r["condition"] == cond and r["value"] == ("" if value is None else value)]
        fall = sum(r["fell"] for r in rs) / len(rs)
        dist = sum(r["distance_m"] for r in rs) / len(rs)
        print(f"{cond:9s} {'' if value is None else value!s:>5}  fall {fall:5.0%}  distance {dist * 100:6.1f} cm"
              f"  ({time.time() - t0:.0f} s)")

    rows, push_rows = kept_rows + rows, kept_push + push_rows
    summary = summarize(rows, push_rows)
    write_csv(out_dir / "episodes.csv", rows)
    write_csv(out_dir / "summary.csv", summary)
    write_csv(out_dir / "pushes.csv", push_rows)
    save_json(out_dir / "eval_config.json", {
        "settings": settings,
        "conditions_in_results": sorted({f"{c}:{v}" for c, v in (cond_key(r["condition"], r["value"]) for r in rows)}),
        "frictions": FRICTIONS, "pushes": PUSHES,
        "recovery": {"window_s": RECOVERY_WINDOW_S, "push_interval_s": PUSH_INTERVAL_S,
                     "pre_push_window_s": PRE_PUSH_WINDOW_S, "nominal_window_stride_s": NOMINAL_WINDOW_STRIDE_S},
        "contact_threshold_N": CONTACT_THRESHOLD, **provenance(),
    })
    try:
        plot(summary, out_dir, f"{label} on {env_id}")
    except ImportError:
        print("matplotlib not installed; skipping plots")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
