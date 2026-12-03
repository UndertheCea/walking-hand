"""3D (spatial / unlocked) stand or walk.

Usage::

    source .venv/bin/activate && export PYTHONPATH=.
    python scripts/run_3d.py                      # walk (default)
    python scripts/run_3d.py --mode stand
    python scripts/run_3d.py --mode walk --push
    python scripts/run_3d.py --mode walk --sweep --out runs/3d_walk_push
    mjpython scripts/run_3d.py --mode walk --render --slow 8

Planar counterpart: ``scripts/run_2d.py``.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

import walking_hand  # noqa: F401
from walking_hand.baseline import ForceMPCGains, Stand3DController, Walk3DController
from walking_hand.baseline.stand3d import SPATIAL_STAND_CTRL
from walking_hand.baseline.viewer_markers import add_viewer_markers, snapshot_arrays

EXPERIMENTS = ["stand", "walk"]
BASE_MODE = "spatial"
# Control rate is 50 Hz (dt=0.02). Fixed 60 s eval episodes.
EPISODE_DURATION_S = 60.0
CONTROL_DT = 0.02
EPISODE_STEPS = int(round(EPISODE_DURATION_S / CONTROL_DT))  # 3000

# Same push ladder as run_2d.py (force range in Newtons; None = no pushes).
PUSH_CONDITIONS = [
    ("no_push", None),
    ("light", (0.10, 0.20)),
    ("default", (0.15, 0.35)),
    ("medium", (0.25, 0.45)),
    ("strong", (0.35, 0.60)),
]
DEFAULT_PUSH = (0.15, 0.35)


def git_short_hash() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def make_env(fingers: str = "3", push_force_range=None, **kwargs):
    """Spatial env; always 3 motors per walking finger (abd, mcp, pip)."""
    if push_force_range is not None:
        kwargs.setdefault("push_force_range", push_force_range)
        kwargs.setdefault("push_interval_range", (1.0, 2.0))
        kwargs.setdefault("push_duration", 0.1)
        kwargs.setdefault("push_axis", "horizontal")
    kwargs.setdefault("max_episode_steps", EPISODE_STEPS)
    return gym.make(
        "WalkingHand-v2",
        base_mode=BASE_MODE,
        finger_config=str(fingers),
        obs_layout="v2",
        **kwargs,
    )


def make_controller(name: str, env):
    raw = env.unwrapped
    if name == "stand":
        c = Stand3DController()
        c.set_env(raw)
        return c
    if name == "walk":
        # Tripod force-MPC walk with Stand3D lean assist.
        walk = Walk3DController(
            raw.model,
            raw.data,
            dt=raw.dt,
            balance_scale=0.45,
            frequency=0.50,
            step_length=0.035,
            step_height=0.016,
            duty=0.70,  # >2/3 so swing windows do not overlap
            max_joint_delta=0.35,
            swing_curl_mcp=0.38,
            swing_curl_pip=0.42,
            settle_steps=55,
            min_palm_height=0.06,
            force_gains=ForceMPCGains(
                vx_des=0.10,
                kp_vx=6.5,
                kp_vy=12.0,
                kp_cy=26.0,
                z_des=0.10,
                pitch_ref=1.20,
                mu=0.7,
                max_dq=0.07,
                force_scale=0.45,
                ax_max=0.50,
                kp_roll=1.5,
            ),
        )
        walk.stand_ctrl = SPATIAL_STAND_CTRL.copy()
        if hasattr(walk.balance, "set_env"):
            walk.balance.set_env(raw)
        walk.set_env(raw)
        return walk
    raise ValueError(name)


def rollout(env, policy, seed: int, max_steps: int | None = None, record_trace: bool = False):
    obs, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    if hasattr(policy, "set_env"):
        policy.set_env(env)

    uprights, heights, rolls, pitches = [], [], [], []
    com_lat, drags, traces = [], [], []
    idx_on, mid_on, ring_on, dual, triple = [], [], [], [], []
    x0 = float(info["x_position"])
    steps = 0
    raw = env.unwrapped
    while True:
        obs, _, term, trunc, info = env.step(policy(obs))
        uprights.append(float(info["upright"]))
        heights.append(float(info["palm_height"]))
        rolls.append(float(info["roll"]))
        pitches.append(float(info["pitch"]))
        com_lat.append(float(info["com_in_support"][1]))
        drags.append(float(info["palm_dragging"]))
        c = raw._contact_flags()
        i_on = float(c[0] > 0.5)
        m_on = float(c[1] > 0.5)
        r_on = float(c[2] > 0.5) if c.shape[0] > 2 else 0.0
        idx_on.append(i_on)
        mid_on.append(m_on)
        ring_on.append(r_on)
        dual.append(float(i_on and m_on))
        triple.append(float(i_on and m_on and r_on))
        if record_trace:
            traces.append(snapshot_arrays(raw))
        steps += 1
        # Stop once the palm/wrist is on the floor — that is a failed tall stand.
        if term or trunc or info["palm_dragging"] or (max_steps is not None and steps >= max_steps):
            break
    fell = bool(term)
    dragged = bool(info["palm_dragging"]) or bool(np.mean(drags) > 0.05)
    # Palm/wrist on the floor is not a successful tall stand, even if upright stays high.
    ok = (not fell) and (not dragged) and float(np.min(heights)) >= 0.06
    dt = float(raw.dt)
    dist = float(info["x_position"]) - x0
    if fell:
        ended = "fell"
    elif dragged:
        ended = "palm_drag"
    elif float(np.min(heights)) < 0.06:
        ended = "too_low"
    else:
        ended = "time_limit"
    return {
        "seed": seed,
        "steps": steps,
        "survived": int(ok),
        "ended": ended,
        "mean_upright": float(np.mean(uprights)),
        "min_upright": float(np.min(uprights)),
        "mean_palm_height": float(np.mean(heights)),
        "min_palm_height": float(np.min(heights)),
        "mean_palm_dragging": float(np.mean(drags)),
        "rms_roll": float(np.sqrt(np.mean(np.square(rolls)))),
        "rms_pitch": float(np.sqrt(np.mean(np.square(pitches)))),
        "max_abs_roll": float(np.max(np.abs(rolls))),
        "mean_abs_com_y": float(np.mean(np.abs(com_lat))),
        "idx_on": float(np.mean(idx_on)),
        "mid_on": float(np.mean(mid_on)),
        "ring_on": float(np.mean(ring_on)),
        "dual": float(np.mean(dual)),
        "triple": float(np.mean(triple)),
        "x_position": float(info["x_position"]),
        "distance": dist,
        "mean_speed": dist / max(steps * dt, 1e-9),
        "traces": traces,
    }


def run_viewer(env, policy, slow: float = 0.0):
    raw = env.unwrapped
    obs, info = env.reset(seed=0)
    if hasattr(policy, "reset"):
        policy.reset()
    if hasattr(policy, "set_env"):
        policy.set_env(raw)
    slow = max(float(slow), 0.1)
    print(
        f"viewer base_mode={raw.base_mode} "
        f"fingers={getattr(raw, 'finger_config', '?')} motors={getattr(raw, 'n_motors', '?')} "
        f"upright={info['upright']:.3f} "
        f"h={info['palm_height']:.3f} roll={info['roll']:.3f}  slow={slow:.1f}x"
    )
    step = 0
    with mujoco.viewer.launch_passive(raw.model, raw.data) as viewer:
        while viewer.is_running():
            t0 = time.time()
            obs, _, term, trunc, info = env.step(policy(obs))
            step += 1
            try:
                add_viewer_markers(viewer, raw)
            except Exception:
                pass
            viewer.sync()
            if term or trunc or info["palm_dragging"]:
                if term:
                    why = "fell"
                elif info["palm_dragging"]:
                    why = "palm_drag"
                else:
                    why = "time_limit"
                print(
                    f"ended {why} at step {step}  upright={info['upright']:.3f} "
                    f"h={info['palm_height']:.3f} roll={info['roll']:.3f}"
                )
                obs, info = env.reset()
                step = 0
                if hasattr(policy, "reset"):
                    policy.reset()
            # Pace slower than realtime: wall sleep = control_dt * slow.
            leftover = raw.dt * slow - (time.time() - t0)
            if leftover > 0:
                time.sleep(leftover)
    env.close()


def exp_config(name: str) -> dict:
    if name == "stand":
        return dict(controller="stand")
    if name == "walk":
        return dict(controller="walk")
    raise ValueError(
        f"unknown exp {name!r}; spatial-only options: {EXPERIMENTS}. "
        "For locked planar stand/walk use scripts/run_2d.py."
    )


def _summarize(name: str, cfg: dict, args, rows, *, condition: str, force) -> dict:
    n_ok = sum(r["survived"] for r in rows)
    n_stable = sum(1 for r in rows if r["survived"] and r["max_abs_roll"] < 0.45)
    force_s = "off" if force is None else f"{force[0]:.2f}-{force[1]:.2f} N"
    summary = {
        "experiment": name,
        "condition": condition,
        "push_force_range": None if force is None else list(force),
        "base_mode": BASE_MODE,
        "controller": cfg["controller"],
        "seeds": args.seeds,
        "survive_rate": n_ok / max(len(rows), 1),
        "stable_rate": n_stable / max(len(rows), 1),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_rms_roll": float(np.mean([r["rms_roll"] for r in rows])),
        "mean_max_abs_roll": float(np.mean([r["max_abs_roll"] for r in rows])),
        "mean_rms_pitch": float(np.mean([r["rms_pitch"] for r in rows])),
        "mean_palm_height": float(np.mean([r["mean_palm_height"] for r in rows])),
        "mean_min_palm_height": float(np.mean([r["min_palm_height"] for r in rows])),
        "mean_speed": float(np.mean([r["mean_speed"] for r in rows])),
        "mean_distance": float(np.mean([r["distance"] for r in rows])),
        "mean_idx_on": float(np.mean([r["idx_on"] for r in rows])),
        "mean_mid_on": float(np.mean([r["mid_on"] for r in rows])),
        "mean_ring_on": float(np.mean([r["ring_on"] for r in rows])),
        "mean_dual": float(np.mean([r["dual"] for r in rows])),
        "mean_triple": float(np.mean([r["triple"] for r in rows])),
        "rows": [{k: v for k, v in r.items() if k != "traces"} for r in rows],
    }
    print(
        f"{name:8s} cond={condition:8s} push={force_s:16s} "
        f"survive {n_ok}/{len(rows)}  stable {n_stable}/{len(rows)}  "
        f"steps={summary['mean_steps']:.0f}  "
        f"h={summary['mean_palm_height']:.3f} (min {summary['mean_min_palm_height']:.3f})  "
        f"max|roll|={summary['mean_max_abs_roll']:.3f}  "
        f"speed={100 * summary['mean_speed']:.2f} cm/s"
    )
    return summary


def run_experiment(name: str, args, *, force=None, condition: str = "single"):
    cfg = exp_config(name)
    env = make_env(fingers=args.fingers, push_force_range=force)
    policy = make_controller(cfg["controller"], env)
    if args.render:
        run_viewer(env, policy, slow=args.slow)
        return None

    rows = [rollout(env, policy, seed=s) for s in range(args.seeds)]
    env.close()
    return _summarize(name, cfg, args, rows, condition=condition, force=force)


def write_results(out: Path, results: list[dict]):
    out.mkdir(parents=True, exist_ok=True)
    meta = {"git": git_short_hash(), "results": results}
    (out / "summary.json").write_text(json.dumps(meta, indent=2))
    with (out / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "condition",
                "push_lo",
                "push_hi",
                "seed",
                "steps",
                "survived",
                "ended",
                "rms_roll",
                "rms_pitch",
                "mean_palm_height",
                "mean_upright",
                "mean_speed",
                "distance",
            ],
        )
        w.writeheader()
        for s in results:
            force = s.get("push_force_range")
            lo = "" if force is None else f"{force[0]:.3f}"
            hi = "" if force is None else f"{force[1]:.3f}"
            for r in s["rows"]:
                w.writerow(
                    {
                        "experiment": s["experiment"],
                        "condition": s.get("condition", "single"),
                        "push_lo": lo,
                        "push_hi": hi,
                        "seed": r["seed"],
                        "steps": r["steps"],
                        "survived": r["survived"],
                        "ended": r["ended"],
                        "rms_roll": r["rms_roll"],
                        "rms_pitch": r["rms_pitch"],
                        "mean_palm_height": r["mean_palm_height"],
                        "mean_upright": r["mean_upright"],
                        "mean_speed": r["mean_speed"],
                        "distance": r["distance"],
                    }
                )
    print(f"wrote {out}/summary.json and episodes.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["stand", "walk", "all"], default="walk", help="stand | walk | all (default: walk)")
    ap.add_argument(
        "--seeds",
        type=int,
        default=5,
        help="how many independent rollouts to run (seed=0..N-1) and average",
    )
    ap.add_argument("--push", action="store_true", help="apply default horizontal pushes (0.15–0.35 N)")
    ap.add_argument(
        "--sweep",
        action="store_true",
        help="sweep push-force levels (no_push→strong) and save CSV under --out",
    )
    ap.add_argument("--out", default="runs/3d")
    ap.add_argument("--render", action="store_true")
    ap.add_argument(
        "--slow",
        type=float,
        default=1.0,
        help="viewer slowdown vs realtime (default 4; try 8 for slower)",
    )
    ap.add_argument(
        "--fingers",
        default="3",
        choices=["2", "3"],
        help="walking fingers (always 3 motors each: abd/mcp/pip)",
    )
    args = ap.parse_args()

    names = EXPERIMENTS if args.mode == "all" else [args.mode]
    results = []

    if args.sweep:
        for name in names:
            for label, force in PUSH_CONDITIONS:
                summary = run_experiment(name, args, force=force, condition=label)
                if summary is not None:
                    results.append(summary)
    else:
        force = DEFAULT_PUSH if args.push else None
        for name in names:
            summary = run_experiment(name, args, force=force, condition="single")
            if summary is not None:
                results.append(summary)

    if args.out and results:
        write_results(Path(args.out), results)


if __name__ == "__main__":
    main()
