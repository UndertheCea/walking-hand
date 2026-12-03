"""2D (planar / locked) stand or walk.

Each walking finger has 3 motors (abd, mcp, pip). Default: 2 fingers → 6 motors.

Usage::

    source .venv/bin/activate && export PYTHONPATH=.
    python scripts/run_2d.py                      # walk (default)
    python scripts/run_2d.py --mode stand
    python scripts/run_2d.py --mode walk --push
    python scripts/run_2d.py --mode stand --sweep --out runs/balance_push
    mjpython scripts/run_2d.py --mode walk --render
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
import mujoco.viewer
import numpy as np

import walking_hand  # noqa: F401
from walking_hand.baseline import Stand2DController, Walk2DController


def git_short_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


PUSH_CONDITIONS = [
    ("no_push", None),
    ("light", (0.10, 0.20)),
    ("default", (0.15, 0.35)),
    ("medium", (0.25, 0.45)),
    ("strong", (0.35, 0.60)),
]

# Tuned elevated walk (tall palm ~10 cm, ~0.5–1 cm/s). No CLI overrides.
WALK_FREQUENCY = 0.5
WALK_STEP_LENGTH = 0.025
WALK_STEP_HEIGHT = 0.012
WALK_DUTY = 0.55
WALK_MAX_JOINT_DELTA = 0.45
WALK_MIN_PALM_HEIGHT = 0.075
WALK_BALANCE_SCALE = 1.0
# Fixed 60 s eval episodes (50 Hz control).
EPISODE_DURATION_S = 60.0
CONTROL_DT = 0.02
EPISODE_STEPS = int(round(EPISODE_DURATION_S / CONTROL_DT))  # 3000


# ---- stand ---------------------------------------------------------------







def stand_rollout(env, policy, seed):
    """Run one episode; return metrics dict."""
    obs, info = env.reset(seed=seed)
    uprights = [float(info["upright"])]
    heights = [float(info["palm_height"])]
    n_push_steps = int(bool(info.get("pushing", False)))
    steps = 0
    while True:
        obs, _, term, trunc, info = env.step(policy(obs))
        uprights.append(float(info["upright"]))
        heights.append(float(info["palm_height"]))
        n_push_steps += int(bool(info.get("pushing", False)))
        steps += 1
        if term or trunc:
            break
    fell = bool(term)
    return {
        "seed": seed,
        "steps": steps,
        "survived": int(not fell),
        "ended": "fell" if fell else "time_limit",
        "mean_upright": float(np.mean(uprights)),
        "min_upright": float(np.min(uprights)),
        "mean_palm_height": float(np.mean(heights)),
        "min_palm_height": float(np.min(heights)),
        "push_steps": n_push_steps,
    }



def stand_make_env(*, push_force_range=None, render: bool = False):
    kwargs = {"finger_config": "2", "max_episode_steps": EPISODE_STEPS}  # 3 motors × 2 fingers = 6
    if push_force_range is not None:
        kwargs["push_force_range"] = push_force_range
        kwargs["push_interval_range"] = (1.0, 2.0)
        kwargs["push_duration"] = 0.1
    if render:
        kwargs["render_mode"] = None
    return gym.make("WalkingHand-v1", **kwargs)


def stand_run_viewer(args):
    """Live viewer via launch_passive (macOS: run this script with mjpython)."""
    force = (0.15, 0.35) if args.push else None
    env = stand_make_env(push_force_range=force, render=True)
    raw = env.unwrapped
    balance = Stand2DController()
    obs, info = env.reset(seed=0)
    print(f"viewer: STAND (Stand2D), upright={info['upright']:.3f}")
    print("Close the window or Ctrl+C to quit.")

    with mujoco.viewer.launch_passive(raw.model, raw.data) as viewer:
        viewer.sync()
        while viewer.is_running():
            step_start = time.time()
            obs, _, term, trunc, info = env.step(balance(obs))
            viewer.sync()
            if term or trunc:
                print(f"ended: {'fell' if term else 'time limit'} upright={info['upright']:.3f}")
                obs, info = env.reset()
            remaining = raw.dt - (time.time() - step_start)
            if remaining > 0:
                time.sleep(remaining)
    env.close()


def stand_policies():
    hold = lambda obs: obs[-9:]  # previous action = keep reset targets (n=9)
    return [("open-loop hold", hold), ("balance hold", Stand2DController())]


def stand_print_condition(name, force, seeds, rows_by_policy):
    force_s = "off" if force is None else f"{force[0]:.2f}-{force[1]:.2f} N"
    print(f"\n=== {name}  push={force_s}  seeds={seeds} ===")
    for pname, rows in rows_by_policy.items():
        steps = [r["steps"] for r in rows]
        upright = [r["mean_upright"] for r in rows]
        ends = [r["ended"] for r in rows]
        n_ok = sum(r["survived"] for r in rows)
        print(
            f"{pname:16s}  survive {n_ok}/{len(rows)}  steps {steps}  "
            f"mean_upright {[round(u, 3) for u in upright]}  ended {ends}"
        )


def stand_run_once(args):
    force = (0.15, 0.35) if args.push else None
    env = stand_make_env(push_force_range=force)
    rows_by_policy = {}
    for name, pol in stand_policies():
        rows_by_policy[name] = [stand_rollout(env, pol, seed) for seed in range(args.seeds)]
    stand_print_condition("single", force, args.seeds, rows_by_policy)
    env.close()
    if args.out:
        stand_write_results(Path(args.out), [("single", force, rows_by_policy)], args)


def stand_run_sweep(args):
    out = Path(args.out or "runs/balance_push")
    all_conditions = []
    for label, force in PUSH_CONDITIONS:
        env = stand_make_env(push_force_range=force)
        rows_by_policy = {}
        for name, pol in stand_policies():
            rows_by_policy[name] = [stand_rollout(env, pol, seed) for seed in range(args.seeds)]
        stand_print_condition(label, force, args.seeds, rows_by_policy)
        all_conditions.append((label, force, rows_by_policy))
        env.close()
    stand_write_results(out, all_conditions, args)


def stand_write_results(out: Path, conditions, args):
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "env_id": "WalkingHand-v1",
        "git": git_short_hash(),
        "seeds": args.seeds,
        "push_interval_range": [1.0, 2.0],
        "push_duration": 0.1,
        "conditions": [
            {
                "name": label,
                "push_force_range": None if force is None else list(force),
            }
            for label, force, _ in conditions
        ],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    episode_path = out / "episodes.csv"
    with episode_path.open("w", newline="") as f:
        fieldnames = [
            "condition",
            "push_lo",
            "push_hi",
            "policy",
            "seed",
            "steps",
            "survived",
            "ended",
            "mean_upright",
            "min_upright",
            "mean_palm_height",
            "min_palm_height",
            "push_steps",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for label, force, rows_by_policy in conditions:
            lo = "" if force is None else f"{force[0]:.3f}"
            hi = "" if force is None else f"{force[1]:.3f}"
            for pname, rows in rows_by_policy.items():
                for r in rows:
                    w.writerow(
                        {
                            "condition": label,
                            "push_lo": lo,
                            "push_hi": hi,
                            "policy": pname,
                            "seed": r["seed"],
                            "steps": r["steps"],
                            "survived": r["survived"],
                            "ended": r["ended"],
                            "mean_upright": f"{r['mean_upright']:.6f}",
                            "min_upright": f"{r['min_upright']:.6f}",
                            "mean_palm_height": f"{r['mean_palm_height']:.6f}",
                            "min_palm_height": f"{r['min_palm_height']:.6f}",
                            "push_steps": r["push_steps"],
                        }
                    )

    summary_rows = []
    summary_path = out / "summary.csv"
    with summary_path.open("w", newline="") as f:
        fieldnames = [
            "condition",
            "push_lo",
            "push_hi",
            "policy",
            "n",
            "survive_rate",
            "mean_steps",
            "mean_upright",
            "mean_min_upright",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for label, force, rows_by_policy in conditions:
            lo = "" if force is None else f"{force[0]:.3f}"
            hi = "" if force is None else f"{force[1]:.3f}"
            for pname, rows in rows_by_policy.items():
                row = {
                    "condition": label,
                    "push_lo": lo,
                    "push_hi": hi,
                    "policy": pname,
                    "n": len(rows),
                    "survive_rate": sum(r["survived"] for r in rows) / len(rows),
                    "mean_steps": float(np.mean([r["steps"] for r in rows])),
                    "mean_upright": float(np.mean([r["mean_upright"] for r in rows])),
                    "mean_min_upright": float(np.mean([r["min_upright"] for r in rows])),
                }
                summary_rows.append(row)
                w.writerow(
                    {
                        **row,
                        "survive_rate": f"{row['survive_rate']:.3f}",
                        "mean_steps": f"{row['mean_steps']:.1f}",
                        "mean_upright": f"{row['mean_upright']:.4f}",
                        "mean_min_upright": f"{row['mean_min_upright']:.4f}",
                    }
                )

    lines = [
        f"Balance push sweep  env=WalkingHand-v1  git={meta['git']}  seeds={args.seeds}",
        "",
    ]
    for row in summary_rows:
        push = "off" if row["push_lo"] == "" else f"{row['push_lo']}-{row['push_hi']} N"
        lines.append(
            f"{row['condition']:10s}  {row['policy']:16s}  push={push:16s}  "
            f"survive={row['survive_rate']:.0%}  mean_steps={row['mean_steps']:.0f}  "
            f"mean_upright={row['mean_upright']:.3f}"
        )
    (out / "summary.txt").write_text("\n".join(lines) + "\n")

    plot_notes = []
    try:
        stand_plot_metric_bars(
            summary_rows,
            out / "survive_rate.png",
            meta["git"],
            metric="survive_rate",
            ylabel="Survive rate (no fall)",
            title="Stand balance vs push — survival",
            ylim=(0.0, 1.05),
        )
        stand_plot_metric_bars(
            summary_rows,
            out / "mean_upright.png",
            meta["git"],
            metric="mean_upright",
            ylabel="Mean upright (episode avg)",
            title="Stand balance vs push — uprightness",
            ylim=None,
        )
        plot_notes.append("survive_rate.png")
        plot_notes.append("mean_upright.png")
    except Exception as exc:  # noqa: BLE001 — plotting is best-effort
        plot_notes.append(f"(plot skipped: {exc})")

    print(f"\nWrote results to {out}/")
    print(f"  {episode_path.name}  {summary_path.name}  summary.txt  {' '.join(plot_notes)}")


def stand_plot_metric_bars(summary_rows, path: Path, git: str, *, metric, ylabel, title, ylim):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = []
    for row in summary_rows:
        if row["condition"] not in conditions:
            conditions.append(row["condition"])
    policies_order = []
    for row in summary_rows:
        if row["policy"] not in policies_order:
            policies_order.append(row["policy"])

    x = np.arange(len(conditions))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, pname in enumerate(policies_order):
        vals = []
        for cond in conditions:
            match = next(
                r for r in summary_rows if r["condition"] == cond and r["policy"] == pname
            )
            vals.append(match[metric])
        ax.bar(x + (i - 0.5) * width, vals, width, label=pname)

    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_xlabel("Push condition")
    ax.set_title(f"{title}  (WalkingHand-v1, {git})")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

# ---- walk ----------------------------------------------------------------





# Named push conditions for the sweep: (label, force_range or None).


def walk_rollout(env, make_policy, seed):
    obs, info = env.reset(seed=seed)
    policy = make_policy(env)
    if hasattr(policy, "reset"):
        policy.reset()
    x0 = info["x_position"]
    uprights = [float(info["upright"])]
    heights = [float(info["palm_height"])]
    n_push_steps = int(bool(info.get("pushing", False)))
    steps = 0
    while True:
        obs, _, term, trunc, info = env.step(policy(obs))
        uprights.append(float(info["upright"]))
        heights.append(float(info["palm_height"]))
        n_push_steps += int(bool(info.get("pushing", False)))
        steps += 1
        if term or trunc:
            break
    fell = bool(term)
    dx = float(info["x_position"] - x0)
    t = steps * env.unwrapped.dt
    speed = dx / t if t > 0 else 0.0
    return {
        "seed": seed,
        "steps": steps,
        "survived": int(not fell),
        "ended": "fell" if fell else "time_limit",
        "distance_m": dx,
        "speed_m_s": speed,
        "mean_upright": float(np.mean(uprights)),
        "min_upright": float(np.min(uprights)),
        "mean_palm_height": float(np.mean(heights)),
        "min_palm_height": float(np.min(heights)),
        "push_steps": n_push_steps,
    }


def walk_make_env(*, push_force_range=None):
    kwargs = {"finger_config": "2", "max_episode_steps": EPISODE_STEPS}  # 3 motors × 2 fingers = 6
    if push_force_range is not None:
        kwargs["push_force_range"] = push_force_range
        kwargs["push_interval_range"] = (1.0, 2.0)
        kwargs["push_duration"] = 0.1
    return gym.make("WalkingHand-v1", **kwargs)


def walk_make_walker(env, args=None):
    raw = env.unwrapped
    walker = Walk2DController(
        raw.model,
        raw.data,
        dt=raw.dt,
        frequency=WALK_FREQUENCY,
        step_length=WALK_STEP_LENGTH,
        step_height=WALK_STEP_HEIGHT,
        duty=WALK_DUTY,
        max_joint_delta=WALK_MAX_JOINT_DELTA,
        min_palm_height=WALK_MIN_PALM_HEIGHT,
        balance_scale=WALK_BALANCE_SCALE,
    )
    walker.set_env(raw)
    return walker


def walk_run_viewer(args):
    env = walk_make_env(push_force_range=(0.15, 0.35) if args.push else None)
    raw = env.unwrapped
    obs, info = env.reset(seed=0)
    walker = walk_make_walker(env)
    walker.reset()
    x0 = info["x_position"]
    print(
        f"viewer: WALK Walk2D  f={WALK_FREQUENCY}Hz  "
        f"upright={info['upright']:.3f}  palm={100*info['palm_height']:.1f}cm"
    )
    with mujoco.viewer.launch_passive(raw.model, raw.data) as viewer:
        viewer.sync()
        while viewer.is_running():
            t0 = time.time()
            obs, _, term, trunc, info = env.step(walker(obs))
            viewer.sync()
            if term or trunc:
                dx = info["x_position"] - x0
                t = env.unwrapped.data.time
                print(
                    f"ended: {'fell' if term else 'time limit'}  "
                    f"dx={100*dx:.1f}cm  v≈{100*dx/max(t,1e-6):.2f}cm/s  "
                    f"palm_h={100*info['palm_height']:.1f}cm"
                )
                obs, info = env.reset()
                walker.reset()
                x0 = info["x_position"]
            rem = raw.dt - (time.time() - t0)
            if rem > 0:
                time.sleep(rem)
    env.close()


def walk_print_rows(label, force, args, rows):
    force_s = "off" if force is None else f"{force[0]:.2f}-{force[1]:.2f} N"
    n_ok = sum(r["survived"] for r in rows)
    speed = [100 * r["speed_m_s"] for r in rows]
    meanh = [100 * r["mean_palm_height"] for r in rows]
    minh = [100 * r["min_palm_height"] for r in rows]
    upright = [round(r["mean_upright"], 3) for r in rows]
    ends = [r["ended"] for r in rows]
    cm_cycle = float(np.mean(speed)) / WALK_FREQUENCY
    print(f"\n=== {label}  Walk2D  push={force_s}  seeds={args.seeds} ===")
    print(
        f"survive {n_ok}/{len(rows)}  speed_cm_s {np.round(speed, 2).tolist()}  "
        f"mean={np.mean(speed):.2f}  cm/cycle≈{cm_cycle:.2f}  "
        f"mean_palm_cm {np.round(meanh, 1).tolist()}  "
        f"min_palm_cm {np.round(minh, 1).tolist()}  "
        f"mean_upright {upright}  ended {ends}"
    )


def walk_run_once(args):
    force = (0.15, 0.35) if args.push else None
    env = walk_make_env(push_force_range=force)
    rows = [walk_rollout(env, lambda e: walk_make_walker(e), seed) for seed in range(args.seeds)]
    walk_print_rows("single", force, args, rows)
    env.close()
    if args.out:
        walk_write_results(Path(args.out), [("single", force, rows)], args)


def walk_run_sweep(args):
    out = Path(args.out or "runs/walk_push")
    all_conditions = []
    for label, force in PUSH_CONDITIONS:
        env = walk_make_env(push_force_range=force)
        rows = [walk_rollout(env, lambda e: walk_make_walker(e), seed) for seed in range(args.seeds)]
        walk_print_rows(label, force, args, rows)
        all_conditions.append((label, force, rows))
        env.close()
    walk_write_results(out, all_conditions, args)


def walk_write_results(out: Path, conditions, args):
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "env_id": "WalkingHand-v1",
        "git": git_short_hash(),
        "controller": "Walk2DController",
        "frequency": WALK_FREQUENCY,
        "step_length": WALK_STEP_LENGTH,
        "step_height": WALK_STEP_HEIGHT,
        "duty": WALK_DUTY,
        "min_palm_height": WALK_MIN_PALM_HEIGHT,
        "seeds": args.seeds,
        "push_interval_range": [1.0, 2.0],
        "push_duration": 0.1,
        "conditions": [
            {
                "name": label,
                "push_force_range": None if force is None else list(force),
            }
            for label, force, _ in conditions
        ],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    episode_path = out / "episodes.csv"
    with episode_path.open("w", newline="") as f:
        fieldnames = [
            "condition",
            "push_lo",
            "push_hi",
            "seed",
            "steps",
            "survived",
            "ended",
            "distance_m",
            "speed_m_s",
            "speed_cm_s",
            "mean_upright",
            "min_upright",
            "mean_palm_height",
            "min_palm_height",
            "push_steps",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for label, force, rows in conditions:
            lo = "" if force is None else f"{force[0]:.3f}"
            hi = "" if force is None else f"{force[1]:.3f}"
            for r in rows:
                w.writerow(
                    {
                        "condition": label,
                        "push_lo": lo,
                        "push_hi": hi,
                        "seed": r["seed"],
                        "steps": r["steps"],
                        "survived": r["survived"],
                        "ended": r["ended"],
                        "distance_m": f"{r['distance_m']:.6f}",
                        "speed_m_s": f"{r['speed_m_s']:.6f}",
                        "speed_cm_s": f"{100 * r['speed_m_s']:.4f}",
                        "mean_upright": f"{r['mean_upright']:.6f}",
                        "min_upright": f"{r['min_upright']:.6f}",
                        "mean_palm_height": f"{r['mean_palm_height']:.6f}",
                        "min_palm_height": f"{r['min_palm_height']:.6f}",
                        "push_steps": r["push_steps"],
                    }
                )

    summary_rows = []
    summary_path = out / "summary.csv"
    with summary_path.open("w", newline="") as f:
        fieldnames = [
            "condition",
            "push_lo",
            "push_hi",
            "n",
            "survive_rate",
            "mean_steps",
            "mean_speed_cm_s",
            "mean_distance_cm",
            "mean_upright",
            "mean_palm_cm",
            "mean_min_palm_cm",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for label, force, rows in conditions:
            lo = "" if force is None else f"{force[0]:.3f}"
            hi = "" if force is None else f"{force[1]:.3f}"
            row = {
                "condition": label,
                "push_lo": lo,
                "push_hi": hi,
                "n": len(rows),
                "survive_rate": sum(r["survived"] for r in rows) / len(rows),
                "mean_steps": float(np.mean([r["steps"] for r in rows])),
                "mean_speed_cm_s": float(np.mean([100 * r["speed_m_s"] for r in rows])),
                "mean_distance_cm": float(np.mean([100 * r["distance_m"] for r in rows])),
                "mean_upright": float(np.mean([r["mean_upright"] for r in rows])),
                "mean_palm_cm": float(np.mean([100 * r["mean_palm_height"] for r in rows])),
                "mean_min_palm_cm": float(np.mean([100 * r["min_palm_height"] for r in rows])),
            }
            summary_rows.append(row)
            w.writerow(
                {
                    **row,
                    "survive_rate": f"{row['survive_rate']:.3f}",
                    "mean_steps": f"{row['mean_steps']:.1f}",
                    "mean_speed_cm_s": f"{row['mean_speed_cm_s']:.3f}",
                    "mean_distance_cm": f"{row['mean_distance_cm']:.2f}",
                    "mean_upright": f"{row['mean_upright']:.4f}",
                    "mean_palm_cm": f"{row['mean_palm_cm']:.2f}",
                    "mean_min_palm_cm": f"{row['mean_min_palm_cm']:.2f}",
                }
            )

    lines = [
        f"Walk push sweep  env=WalkingHand-v1  Walk2D  "
        f"f={WALK_FREQUENCY}Hz  git={meta['git']}  seeds={args.seeds}",
        "",
    ]
    for row in summary_rows:
        push = "off" if row["push_lo"] == "" else f"{row['push_lo']}-{row['push_hi']} N"
        lines.append(
            f"{row['condition']:10s}  push={push:16s}  "
            f"survive={row['survive_rate']:.0%}  "
            f"speed={row['mean_speed_cm_s']:.2f} cm/s  "
            f"dist={row['mean_distance_cm']:.1f} cm  "
            f"palm={row['mean_palm_cm']:.1f} cm  "
            f"upright={row['mean_upright']:.3f}"
        )
    (out / "summary.txt").write_text("\n".join(lines) + "\n")

    plot_notes = []
    try:
        walk_plot_metric_bars(
            summary_rows,
            out / "survive_rate.png",
            meta["git"],
            "Walk2D",
            metric="survive_rate",
            ylabel="Survive rate (no fall)",
            title="Walk vs push — survival",
            ylim=(0.0, 1.05),
        )
        walk_plot_metric_bars(
            summary_rows,
            out / "mean_speed.png",
            meta["git"],
            "Walk2D",
            metric="mean_speed_cm_s",
            ylabel="Mean forward speed (cm/s)",
            title="Walk vs push — speed",
            ylim=None,
        )
        walk_plot_metric_bars(
            summary_rows,
            out / "mean_palm_height.png",
            meta["git"],
            "Walk2D",
            metric="mean_palm_cm",
            ylabel="Mean palm height (cm)",
            title="Walk vs push — palm height",
            ylim=None,
        )
        plot_notes.extend(["survive_rate.png", "mean_speed.png", "mean_palm_height.png"])
    except Exception as exc:  # noqa: BLE001
        plot_notes.append(f"(plot skipped: {exc})")

    print(f"\nWrote results to {out}/")
    print(f"  {episode_path.name}  {summary_path.name}  summary.txt  {' '.join(plot_notes)}")


def walk_plot_metric_bars(summary_rows, path: Path, git: str, mode: str, *, metric, ylabel, title, ylim):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = [row["condition"] for row in summary_rows]
    vals = [row[metric] for row in summary_rows]
    x = np.arange(len(conditions))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x, vals, width=0.55, color="#4C78A8")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_xlabel("Push condition")
    ax.set_title(f"{title}  ({mode}, WalkingHand-v1, {git})")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--mode", choices=["stand", "walk"], default="walk", help="stand or walk (default: walk)")
    ap.add_argument("--seeds", type=int, default=5, help="independent rollouts to average")
    ap.add_argument("--push", action="store_true", help="apply default horizontal pushes")
    ap.add_argument("--sweep", action="store_true", help="sweep push-force levels; save CSV/plots")
    ap.add_argument("--out", type=str, default="runs/2d", help="output directory")
    ap.add_argument("--render", action="store_true", help="live MuJoCo viewer (mjpython on macOS)")
    args = ap.parse_args()

    if args.mode == "stand":
        if args.render:
            stand_run_viewer(args)
        elif args.sweep:
            stand_run_sweep(args)
        else:
            stand_run_once(args)
        return

    if args.render:
        walk_run_viewer(args)
    elif args.sweep:
        walk_run_sweep(args)
    else:
        walk_run_once(args)


if __name__ == "__main__":
    main()
