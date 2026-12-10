#!/usr/bin/env python3
"""Record the comparison catalog's condition-matched clips, up to 30 seconds each.

Uses one episode per condition at seed 1000. Full 20-episode quantitative results
are stored separately and are never replaced by these demonstration recordings.
Run with --index-only after copying new videos into their registered folders.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

from comparison_data import REPO_ROOT, load_catalog, refresh_video_index

OUT_ROOT = REPO_ROOT / "runs/compare_videos"
EVAL = REPO_ROOT / "scripts/eval_policy.py"


def main() -> int:
    catalog, methods = load_catalog()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods", nargs="+", choices=list(methods), default=list(methods))
    ap.add_argument("--conditions", nargs="+", choices=["nominal", "friction", "push"],
                    default=["nominal", "friction", "push"])
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--index-only", action="store_true", help="index existing clips without recording")
    args = ap.parse_args()
    if args.index_only:
        index = refresh_video_index(catalog, methods)
        print(f"Indexed {len(index['videos'])} verified clips (up to 30 s).")
        return 0

    if any(methods[name].family == "baseline" for name in args.methods):
        snapshot = REPO_ROOT / "runs/comparison/baseline_defaults.json"
        active = REPO_ROOT / "configs/baseline_defaults.json"
        if snapshot.read_bytes() != active.read_bytes():
            ap.error("Classical parameters changed since the comparison was evaluated. Update the evaluation dataset first.")
    records = {r["method_id"]: r for r in catalog["methods"]}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, name in enumerate(args.methods, 1):
        method = methods[name]
        out = method.video_config.parent
        cmd = [sys.executable, "-u", str(EVAL), "--conditions", *args.conditions,
               "--episodes", "1", "--seed-base", str(catalog["seed_base"]),
               "--max-episode-steps", str(catalog["video_max_episode_steps"]),
               "--video", "1", "--camera", "track", "--push-axis", "sagittal", "--out", str(out)]
        if method.family == "baseline":
            cmd += ["--controller", name, "--env", method.env_id]
        else:
            if method.run_dir is None:
                ap.error(f"Missing frozen checkpoint path for {name}")
            for relative, expected in records[name]["input_sha256"].items():
                actual = hashlib.sha256((method.run_dir / relative).read_bytes()).hexdigest()
                if actual != expected:
                    ap.error(f"Frozen checkpoint changed: {name}/{relative}")
            cmd += ["--run", str(method.run_dir), "--model", "best"]
        if args.fresh:
            cmd.append("--fresh")
        print(f"[{i}/{len(args.methods)}] RECORD {name}: up to 30 s per clip", flush=True)
        if args.dry_run:
            print(" ".join(cmd))
            continue
        start = time.monotonic()
        with (OUT_ROOT / (name + ".log")).open("w") as log:
            result = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            failed.append(name)
            print(f"  FAILED {name}; inspect its recording log", flush=True)
        else:
            print(f"  OK in {time.monotonic() - start:.0f} s", flush=True)
    if failed:
        print("Failed:", ", ".join(failed))
        return 1
    if not args.dry_run:
        index = refresh_video_index(catalog, methods)
        print(f"Indexed {len(index['videos'])} clips.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
