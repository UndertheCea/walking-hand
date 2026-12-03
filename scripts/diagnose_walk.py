"""Diagnose Walk2D / Walk3D: palm desired vs actual, CoM vs support polygon.

Usage::

    source .venv/bin/activate && export PYTHONPATH=.
    pip install matplotlib   # if needed

    python scripts/diagnose_walk.py --dim 2                 # planar Walk2D
    python scripts/diagnose_walk.py --dim 3                 # spatial Walk3D
    python scripts/diagnose_walk.py --dim 3 --seconds 20 --out runs/diag_3d
    python scripts/diagnose_walk.py --dim 3 --push
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

import walking_hand  # noqa: F401
from walking_hand.baseline import ForceMPCGains, Walk2DController, Walk3DController
from walking_hand.baseline.stand3d import SPATIAL_STAND_CTRL
from walking_hand.baseline.walk_diagnostics import plot_diagnostics, record_walk

# Match baseline eval control rate; default shorter for quick plots.
CONTROL_DT = 0.02


def make_2d_env(*, push: bool, max_steps: int):
    kwargs = {"finger_config": "2", "max_episode_steps": max_steps}
    if push:
        kwargs["push_force_range"] = (0.15, 0.35)
        kwargs["push_interval_range"] = (1.0, 2.0)
        kwargs["push_duration"] = 0.1
    return gym.make("WalkingHand-v1", **kwargs)


def make_3d_env(*, push: bool, max_steps: int):
    kwargs = {
        "base_mode": "spatial",
        "finger_config": "3",
        "obs_layout": "v2",
        "max_episode_steps": max_steps,
    }
    if push:
        kwargs["push_force_range"] = (0.15, 0.35)
        kwargs["push_interval_range"] = (1.0, 2.0)
        kwargs["push_duration"] = 0.1
        kwargs["push_axis"] = "horizontal"
    return gym.make("WalkingHand-v2", **kwargs)


def make_2d_walker(env):
    # Same hardcoded gains as scripts/run_2d.py
    raw = env.unwrapped
    w = Walk2DController(
        raw.model,
        raw.data,
        dt=raw.dt,
        frequency=0.5,
        step_length=0.025,
        step_height=0.012,
        duty=0.55,
        max_joint_delta=0.45,
        min_palm_height=0.075,
        balance_scale=1.0,
    )
    w.set_env(raw)
    return w


def make_3d_walker(env):
    # Same hardcoded gains as scripts/run_3d.py
    raw = env.unwrapped
    w = Walk3DController(
        raw.model,
        raw.data,
        dt=raw.dt,
        balance_scale=0.45,
        frequency=0.50,
        step_length=0.035,
        step_height=0.016,
        duty=0.70,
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
    w.stand_ctrl = SPATIAL_STAND_CTRL.copy()
    w.set_env(raw)
    if hasattr(w.balance, "set_env"):
        w.balance.set_env(raw)
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", choices=["2", "3"], required=True, help="2 = Walk2D planar, 3 = Walk3D spatial")
    ap.add_argument("--seconds", type=float, default=20.0, help="rollout length (default 20 s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--out", type=str, default=None, help="output directory (default runs/diag_2d or diag_3d)")
    args = ap.parse_args()

    max_steps = int(round(args.seconds / CONTROL_DT))
    out = Path(args.out or (f"runs/diag_{args.dim}d"))

    if args.dim == "2":
        env = make_2d_env(push=args.push, max_steps=max_steps)
        policy = make_2d_walker(env)
    else:
        env = make_3d_env(push=args.push, max_steps=max_steps)
        policy = make_3d_walker(env)

    print(
        f"recording {type(policy).__name__}  seed={args.seed}  "
        f"T={args.seconds:.1f}s ({max_steps} steps)  push={'on' if args.push else 'off'}"
    )
    trace = record_walk(env, policy, seed=args.seed, max_steps=max_steps)
    env.close()

    refs = trace["refs"]
    print(
        f"desired refs: z={refs['z_des']:.3f} m  vx={refs['vx_des']:.3f} m/s  "
        f"pitch={refs['pitch_des']:.3f} rad  ended={trace['ended']}  steps={trace['steps']}"
    )
    print(
        f"actual end: palm_z={trace['palm_pos'][-1, 2]:.3f}  "
        f"roll={trace['palm_rpy'][-1, 0]:.3f}  pitch={trace['palm_rpy'][-1, 1]:.3f}  "
        f"|com_rel|_mean={np.mean(np.linalg.norm(trace['com_rel'], axis=1)):.4f} m"
    )

    try:
        paths = plot_diagnostics(trace, out)
    except ImportError:
        print("matplotlib is required for plots: pip install matplotlib", file=sys.stderr)
        raise SystemExit(1)

    print(f"\nwrote {out}/")
    for p in paths:
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
