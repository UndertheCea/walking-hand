#!/usr/bin/env python3
"""Batch-eval planar baselines at 20 episodes to match PPO fair comparisons.

Writes under runs/baseline_results/robustness/<controller>/.

From the walking-hand repo root:

    python scripts/run_baseline_robustness.py
    python scripts/run_baseline_robustness.py --controllers tip2d_cl com2d_cl
    python scripts/run_baseline_robustness.py --fresh   # redo even if present

Matches walk_v1_push / walk_v1_slip50 eval settings: 20 eps, seed_base 1000,
nominal + friction + push, sagittal pushes, WalkingHand-v3, 3000 steps.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "runs" / "baseline_results" / "robustness"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "eval_policy.py"

CONTROLLERS = [
    "tip2d_ol",
    "tip2d_cl",
    "com2d_ol",
    "com2d_cl",
    "cp2d_ol",
    "cp2d_cl",
    "wbc2d_ol",
    "wbc2d_cl",
    "force2d_ol",
    "force2d_cl",
]


def already_done(out_dir: Path, episodes: int) -> bool:
    summary = out_dir / "summary.csv"
    cfg = out_dir / "eval_config.json"
    if not summary.is_file() or not cfg.is_file():
        return False
    try:
        settings = json.loads(cfg.read_text()).get("settings", {})
        return int(settings.get("episodes", -1)) == episodes
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controllers", nargs="+", default=CONTROLLERS, choices=CONTROLLERS)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--env", default="WalkingHand-v3")
    ap.add_argument(
        "--conditions",
        nargs="+",
        default=["nominal", "friction", "push"],
        help="same grid as PPO evals by default",
    )
    ap.add_argument("--fresh", action="store_true", help="pass --fresh to eval_policy (replace folder)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Output root: {OUT_ROOT.relative_to(REPO_ROOT)}")
    print(f"Controllers ({len(args.controllers)}): {', '.join(args.controllers)}")
    print(
        f"Settings: env={args.env} episodes={args.episodes} seed_base={args.seed_base} "
        f"conditions={args.conditions}"
    )

    t_all = time.time()
    failed: list[str] = []
    skipped: list[str] = []
    ran: list[str] = []

    for i, ctrl in enumerate(args.controllers, 1):
        out_dir = OUT_ROOT / ctrl
        log_path = OUT_ROOT / f"{ctrl}.log"
        if already_done(out_dir, args.episodes) and not args.fresh:
            print(f"[{i}/{len(args.controllers)}] SKIP {ctrl} (already {args.episodes} eps in {out_dir.name}/)")
            skipped.append(ctrl)
            continue

        cmd = [
            sys.executable,
            str(EVAL_SCRIPT),
            "--controller",
            ctrl,
            "--env",
            args.env,
            "--conditions",
            *args.conditions,
            "--episodes",
            str(args.episodes),
            "--seed-base",
            str(args.seed_base),
            "--push-axis",
            "sagittal",
            "--video",
            "0",
            "--out",
            str(out_dir),
        ]
        if args.fresh:
            cmd.append("--fresh")

        print(f"[{i}/{len(args.controllers)}] RUN  {ctrl} -> {out_dir.relative_to(REPO_ROOT)}")
        if args.dry_run:
            print("  ", " ".join(cmd))
            continue

        t0 = time.time()
        with log_path.open("w") as log:
            log.write(" ".join(cmd) + "\n\n")
            log.flush()
            proc = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        dt = time.time() - t0
        if proc.returncode != 0:
            print(f"  FAIL {ctrl} after {dt:.0f}s — see {log_path.relative_to(REPO_ROOT)}")
            failed.append(ctrl)
        else:
            print(f"  OK   {ctrl} in {dt:.0f}s")
            ran.append(ctrl)

    print(
        f"\nDone in {time.time() - t_all:.0f}s — ran={len(ran)} skipped={len(skipped)} failed={len(failed)}"
    )
    if failed:
        print("Failed:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
