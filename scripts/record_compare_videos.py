#!/usr/bin/env python3
"""Record nominal / friction / push videos for the compare app.

Writes under runs/compare_videos/<method_id>/videos/:
  nominal_seed1000.mp4
  friction_0.3_seed1000.mp4
  push_0.6_seed1000.mp4
  ...

Uses 1 episode per condition value (same seeds as fair eval). Does not overwrite
robustness CSVs.

From walking-hand/:

    python scripts/record_compare_videos.py
    python scripts/record_compare_videos.py --methods tip2d_cl walk_v1_push
    python scripts/record_compare_videos.py --conditions friction push
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "runs" / "compare_videos"
EVAL = REPO_ROOT / "scripts" / "eval_policy.py"

BASELINES = [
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
RL_RUNS = ["walk_v1_push", "walk_v1_slip30", "walk_v1_slip50"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=BASELINES + RL_RUNS)
    ap.add_argument("--conditions", nargs="+", default=["nominal", "friction", "push"])
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []

    for i, name in enumerate(args.methods, 1):
        out = OUT_ROOT / name
        cmd = [
            sys.executable,
            str(EVAL),
            "--conditions",
            *args.conditions,
            "--episodes",
            "1",
            "--seed-base",
            str(args.seed_base),
            "--video",
            "1",
            "--push-axis",
            "sagittal",
            "--out",
            str(out),
        ]
        if name in BASELINES:
            cmd += ["--controller", name, "--env", "WalkingHand-v3"]
        elif name in RL_RUNS:
            run = REPO_ROOT / "runs" / name
            if not run.is_dir():
                print(f"[{i}/{len(args.methods)}] SKIP {name} (missing runs/{name})")
                continue
            cmd += ["--run", str(run), "--model", "best"]
        else:
            print(f"[{i}/{len(args.methods)}] SKIP unknown method {name}")
            continue
        if args.fresh:
            cmd.append("--fresh")

        print(f"[{i}/{len(args.methods)}] RECORD {name} -> {out.relative_to(REPO_ROOT)}")
        if args.dry_run:
            print(" ", " ".join(cmd))
            continue

        t0 = time.time()
        log = OUT_ROOT / f"{name}.log"
        with log.open("w") as f:
            f.write(" ".join(cmd) + "\n\n")
            f.flush()
            proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=f, stderr=subprocess.STDOUT, check=False)
        if proc.returncode != 0:
            print(f"  FAIL after {time.time() - t0:.0f}s — {log.relative_to(REPO_ROOT)}")
            failed.append(name)
        else:
            n_vid = len(list((out / "videos").glob("*.mp4"))) if (out / "videos").is_dir() else 0
            print(f"  OK   {n_vid} videos in {time.time() - t0:.0f}s")

    if failed:
        print("Failed:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
