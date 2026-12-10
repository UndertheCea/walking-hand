"""2D (planar) walk baselines — tip-IK gait or CoM-FSM foothold walk.

Each walking finger has 3 motors (abd, mcp, pip). Default: 2 fingers → 6 motors.

Usage::

    source .venv/bin/activate && export PYTHONPATH=.
    python scripts/run_2d.py                      # tip-IK CL (default)
    python scripts/run_2d.py --strategy tip --controller cl
    python scripts/run_2d.py --strategy com --controller cl
    python scripts/run_2d.py --strategy com --controller ol
    mjpython scripts/run_2d.py --render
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
from walking_hand.baseline import (
    ClosedLoopComFsmWalk2D,
    ClosedLoopRaibertWalk2D,
    ClosedLoopTipWalk2D,
    OpenLoopComFsmWalk2D,
    OpenLoopRaibertWalk2D,
    OpenLoopTipWalk2D,
    Stand2DController,
)
from walking_hand.baseline.com_fsm_walk import FSM_STEP_LENGTH
from walking_hand.baseline.height_force_walk import HeightForceWalk2D
from walking_hand.baseline.raibert_walk import CP_STEP_BIAS
from walking_hand.baseline.wbc_walk import ClosedLoopWBCWalk2D, OpenLoopWBCWalk2D
from walking_hand.baseline.gait_core import (
    GAIT_BALANCE_SCALE,
    GAIT_DUTY,
    GAIT_FREQUENCY,
    GAIT_MAX_JOINT_DELTA,
    GAIT_RECOVER_STEPS,
    GAIT_SETTLE_STEPS,
    GAIT_STEP_HEIGHT,
    WALK_STEP_LENGTH,
)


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

# Walk gait params (shared OL/CL; forward step = WALK_STEP_LENGTH).
GAIT_FREQ = GAIT_FREQUENCY
GAIT_H = GAIT_STEP_HEIGHT
GAIT_DUTY_C = GAIT_DUTY
GAIT_DQ = GAIT_MAX_JOINT_DELTA
GAIT_BAL = GAIT_BALANCE_SCALE
GAIT_SETTLE = GAIT_SETTLE_STEPS
GAIT_RECOVER = GAIT_RECOVER_STEPS
# Legacy names used in print/meta.
WALK_FREQUENCY = GAIT_FREQ
WALK_STEP_HEIGHT = GAIT_H
WALK_DUTY = GAIT_DUTY_C
WALK_MAX_JOINT_DELTA = GAIT_DQ
WALK_BALANCE_SCALE = GAIT_BAL
WALK_SETTLE_STEPS = GAIT_SETTLE
WALK_RECOVER_STEPS = GAIT_RECOVER
# Fixed 60 s eval episodes (50 Hz control).
EPISODE_DURATION_S = 60.0
CONTROL_DT = 0.02
EPISODE_STEPS = int(round(EPISODE_DURATION_S / CONTROL_DT))  # 3000


# ---- walk ----------------------------------------------------------------






# Named push conditions for the sweep: (label, force_range or None).


def walk_rollout(env, make_policy, seed):
    obs, info = env.reset(seed=seed)
    policy = make_policy(env)
    if hasattr(policy, "set_env"):
        policy.set_env(env)
    # Settle on stand before starting the gait (no pitch-limit catch).
    balance = getattr(policy, "balance", None)
    if balance is not None:
        if hasattr(balance, "set_env"):
            balance.set_env(env)
        for _ in range(WALK_SETTLE_STEPS):
            obs, _, term, trunc, info = env.step(balance(obs))
            if term or trunc:
                break
    if hasattr(policy, "reset"):
        policy.reset()
    x0 = info["x_position"]
    uprights = [float(info["upright"])]
    heights = [float(info["palm_height"])]
    drags = [float(info.get("palm_dragging", 0.0))]
    n_push_steps = int(bool(info.get("pushing", False)))
    steps = 0
    while True:
        obs, _, term, trunc, info = env.step(policy(obs))
        uprights.append(float(info["upright"]))
        heights.append(float(info["palm_height"]))
        drags.append(float(info.get("palm_dragging", 0.0)))
        n_push_steps += int(bool(info.get("pushing", False)))
        steps += 1
        if term or trunc:
            break
    # Align with Austin eval_policy.py: fall = env terminated only.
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
        "palm_drag_frac": float(np.mean(drags)),
        "push_steps": n_push_steps,
    }


def walk_make_env(*, push_force_range=None):
    kwargs = {"finger_config": "2", "max_episode_steps": EPISODE_STEPS}  # 3 motors × 2 fingers = 6
    if push_force_range is not None:
        kwargs["push_force_range"] = push_force_range
        kwargs["push_interval_range"] = (1.0, 2.0)
        kwargs["push_duration"] = 0.1
    return gym.make("WalkingHand-v3", **kwargs)


def walk_make_walker(
    env,
    args=None,
    *,
    loop: str | None = None,
    strategy: str | None = None,
    step_length: float | None = None,
):
    """Planar walk strategies: tip|com|cp|wbc|force."""
    raw = env.unwrapped
    balance = Stand2DController()
    balance.set_env(raw)
    kind = loop or (getattr(args, "controller", "cl") if args is not None else "cl")
    strat = strategy or (getattr(args, "strategy", "tip") if args is not None else "tip")
    from walking_hand.baseline.tuned_defaults import saved_controller
    explicit_length = step_length if step_length is not None else getattr(args, "step_length", None)
    tuned = saved_controller(env, strat, "2d", kind, explicit_length)
    if tuned is not None:
        return tuned
    if step_length is not None:
        L = float(step_length)
    elif args is not None and getattr(args, "step_length", None) is not None:
        L = float(args.step_length)
    else:
        L = {
            "com": float(FSM_STEP_LENGTH),
            "cp": float(CP_STEP_BIAS),
            "wbc": 0.0100,
            "force": -0.0200,
        }.get(strat, float(WALK_STEP_LENGTH))

    if strat == "wbc":
        cls = OpenLoopWBCWalk2D if kind == "ol" else ClosedLoopWBCWalk2D
        walker = cls(raw.model, raw.data, dt=raw.dt, step_length=L)
        walker.set_env(raw)
        return walker
    if strat == "force":
        walker = HeightForceWalk2D(
            raw.model, raw.data, dt=raw.dt, closed_loop=(kind == "cl"), step_length=L
        )
        walker.set_env(raw)
        return walker
    if strat == "com":
        cls = OpenLoopComFsmWalk2D if kind == "ol" else ClosedLoopComFsmWalk2D
        kw = dict(
            step_length=L,
            settle_steps=GAIT_SETTLE,
            balance_scale=GAIT_BAL,
            balance=balance,
        )
        if kind == "cl":
            kw["recover_steps"] = GAIT_RECOVER
    elif strat == "cp":
        cls = OpenLoopRaibertWalk2D if kind == "ol" else ClosedLoopRaibertWalk2D
        if kind == "cl":
            # Use Raibert's tuned defaults, without shared tip-gait overrides.
            kw = dict(balance=balance)
            if step_length is not None or (args is not None and getattr(args, "step_length", None) is not None):
                kw["step_bias"] = L
        else:
            kw = dict(
                step_bias=L,
                settle_steps=GAIT_SETTLE,
                balance_scale=GAIT_BAL,
                balance=balance,
            )
    else:
        cls = OpenLoopTipWalk2D if kind == "ol" else ClosedLoopTipWalk2D
        kw = dict(
            frequency=GAIT_FREQ,
            step_length=L,
            step_height=GAIT_H,
            duty=GAIT_DUTY_C,
            max_joint_delta=GAIT_DQ,
            settle_steps=GAIT_SETTLE,
            balance_scale=GAIT_BAL,
            balance=balance,
        )
        if kind == "cl":
            kw["recover_steps"] = GAIT_RECOVER
    walker = cls(raw.model, raw.data, dt=raw.dt, **kw)
    walker.set_env(raw)
    return walker


def walk_run_viewer(args):
    env = walk_make_env(push_force_range=(0.15, 0.35) if args.push else None)
    raw = env.unwrapped
    obs, info = env.reset(seed=0)
    walker = walk_make_walker(env, args)
    walker.reset()
    x0 = info["x_position"]
    strat = getattr(args, "strategy", "tip")
    print(
        f"viewer: WALK 2D strategy={strat} loop={args.controller}  "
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


def _ctrl_id(args) -> str:
    """Eval-style name: strategy + plane + loop, e.g. tip2d_cl."""
    strat = getattr(args, "strategy", "tip")
    loop = getattr(args, "controller", "cl")
    return f"{strat}2d_{loop}"


def walk_print_rows(label, force, args, rows):
    force_s = "off" if force is None else f"{force[0]:.2f}-{force[1]:.2f} N"
    n_ok = sum(r["survived"] for r in rows)
    speed = [100 * r["speed_m_s"] for r in rows]
    meanh = [100 * r["mean_palm_height"] for r in rows]
    minh = [100 * r["min_palm_height"] for r in rows]
    upright = [round(r["mean_upright"], 3) for r in rows]
    ends = [r["ended"] for r in rows]
    cm_cycle = float(np.mean(speed)) / WALK_FREQUENCY
    print(f"\n=== {label}  {_ctrl_id(args)}  push={force_s}  seeds={args.seeds} ===")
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
    rows = [walk_rollout(env, lambda e: walk_make_walker(e, args), seed) for seed in range(args.seeds)]
    walk_print_rows("single", force, args, rows)
    env.close()
    if args.out:
        walk_write_results(Path(args.out), [("single", force, rows)], args)


def walk_run_sweep(args):
    out = Path(args.out or "runs/walk_push")
    all_conditions = []
    for label, force in PUSH_CONDITIONS:
        env = walk_make_env(push_force_range=force)
        rows = [walk_rollout(env, lambda e: walk_make_walker(e, args), seed) for seed in range(args.seeds)]
        walk_print_rows(label, force, args, rows)
        all_conditions.append((label, force, rows))
        env.close()
    walk_write_results(out, all_conditions, args)


def walk_write_results(out: Path, conditions, args):
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "env_id": "WalkingHand-v3",
        "git": git_short_hash(),
        "strategy": getattr(args, "strategy", "tip"),
        "controller": _ctrl_id(args),
        "frequency": WALK_FREQUENCY,
        "step_length": (
            float(args.step_length)
            if getattr(args, "step_length", None) is not None
            else float(WALK_STEP_LENGTH)
        ),
        "step_height": WALK_STEP_HEIGHT,
        "duty": WALK_DUTY,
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
        f"Walk push sweep  env=WalkingHand-v3  {meta['controller']}  "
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
            meta["controller"],
            metric="survive_rate",
            ylabel="Survive rate (no fall)",
            title="Walk vs push — survival",
            ylim=(0.0, 1.05),
        )
        walk_plot_metric_bars(
            summary_rows,
            out / "mean_speed.png",
            meta["git"],
            meta["controller"],
            metric="mean_speed_cm_s",
            ylabel="Mean forward speed (cm/s)",
            title="Walk vs push — speed",
            ylim=None,
        )
        walk_plot_metric_bars(
            summary_rows,
            out / "mean_palm_height.png",
            meta["git"],
            meta["controller"],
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
    ax.set_title(f"{title}  ({mode}, WalkingHand-v3, {git})")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--strategy",
        choices=["tip", "com", "cp", "wbc", "force"],
        default="tip",
        help="tip|com|cp|wbc|force (params from configs/baseline_defaults.json when present)",
    )
    ap.add_argument(
        "--controller",
        choices=["cl", "ol"],
        default="cl",
        help="closed-loop (default) or open-loop walk",
    )
    ap.add_argument(
        "--step-length",
        type=float,
        default=None,
        help=f"tip/foothold step length in meters (tip default {WALK_STEP_LENGTH}, com default {FSM_STEP_LENGTH})",
    )
    ap.add_argument("--seeds", type=int, default=5, help="independent rollouts to average")
    ap.add_argument("--push", action="store_true", help="apply default horizontal pushes")
    ap.add_argument("--sweep", action="store_true", help="sweep push-force levels; save CSV/plots")
    ap.add_argument("--out", type=str, default="runs/2d_walk", help="output directory")
    ap.add_argument("--render", action="store_true", help="live MuJoCo viewer (mjpython on macOS)")
    args = ap.parse_args()

    if args.render:
        walk_run_viewer(args)
    elif args.sweep:
        walk_run_sweep(args)
    else:
        walk_run_once(args)


if __name__ == "__main__":
    main()
