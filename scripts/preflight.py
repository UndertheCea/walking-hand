"""Pre-run checks for RL training: does this run follow the repo rules (CLAUDE.md) and ours?

Called automatically by train_ppo.py (skip with --skip-preflight, which is recorded in the run's
config.json). Can also be run by hand:

    python scripts/preflight.py --env WalkingHand-v3 --limit-guard terminate

Each check is PASS, WARN or FAIL. Any FAIL stops training unless --skip-preflight is given.

    branch        on a train/<name>-<topic> branch                         (CLAUDE.md rule 4)   FAIL
    env files     no env files changed on this branch vs origin/main        (rule 3)             FAIL
    rebased       origin/main is an ancestor of HEAD (no missed [ENV] merge) (rule 4)           WARN
    clean tree    no uncommitted changes in tracked files, so the recorded git hash is exact    WARN
    env id        a current env id (v3/v4; not the v0/v1/v2 aliases of the pre-fix envs)       FAIL for v0-v2
    limit guard   BaseLimitGuard on (the hand may not lean on a base joint limit)               WARN if off
    walk rules    walking-rule guards R1 flight / R2 alternation / R3 non-tip on               WARN if any off
    frozen config started from a configs/*.json file, so tactile RL can reuse the same settings WARN if not

WARN does not stop a run; every result is saved in config.json["preflight"].
"""
from __future__ import annotations

import argparse
import re
import subprocess

import rl_common  # noqa: F401  (puts the repo root on sys.path)
from rl_common import REPO_ROOT

ENV_PATTERNS = (r"^models/thing_hand/", r"^walking_hand/envs/", r"^walking_hand/__init__\.py$",
                r"^requirements\.txt$", r"^docker/", r"^docker-compose\.yml$")


def _git(*args, timeout=20):
    r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout.strip()


def run_checks(env_id: str, limit_guard: str, config_file: str | None, fetch: bool = True,
               walk_guards: dict | None = None) -> list[dict]:
    res = []

    def add(name, status, msg):
        res.append({"check": name, "status": status, "detail": msg})

    try:
        _, branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    except Exception as exc:  # noqa: BLE001
        add("git", "FAIL", f"git not available: {exc!r}")
        return res
    add("branch", "PASS" if re.match(r"^train/[^/]+$", branch) else "FAIL",
        f"on {branch!r}" + ("" if branch.startswith("train/") else "; training must run on a train/<name>-<topic> branch"))

    fetched = False
    if fetch:
        try:
            fetched = _git("fetch", "--quiet", "origin", "main", timeout=30)[0] == 0
        except Exception:  # noqa: BLE001
            fetched = False
    code, base = _git("merge-base", "HEAD", "origin/main")
    if code != 0:
        add("env files", "WARN", "no origin/main ref; could not compare")
    else:
        _, committed = _git("diff", "--name-only", f"{base}..HEAD")
        _, working = _git("diff", "--name-only", "HEAD")
        changed = sorted(set(filter(None, committed.splitlines() + working.splitlines())))
        env_changed = [f for f in changed if any(re.search(p, f) for p in ENV_PATTERNS)]
        add("env files", "FAIL" if env_changed else "PASS",
            f"env files changed on this branch: {env_changed} (env changes need their own [ENV] PR)" if env_changed
            else "no env files changed vs origin/main")
        _, main_head = _git("rev-parse", "origin/main")
        behind = _git("rev-list", "--count", "HEAD..origin/main")[1]
        add("rebased", "PASS" if base == main_head else "WARN",
            ("up to date with origin/main" if base == main_head
             else f"{behind} commit(s) behind origin/main; rebase before reporting results")
            + ("" if fetched else " (origin/main not refreshed: offline?)"))

    _, dirty = _git("status", "--porcelain", "--untracked-files=no")
    add("clean tree", "PASS" if not dirty else "WARN",
        "no uncommitted changes" if not dirty else
        "uncommitted changes in tracked files; config.json records the commit plus a dirty flag:\n      "
        + dirty.replace("\n", "\n      "))

    m = re.search(r"-v(\d+)$", env_id)
    if not m:
        add("env id", "WARN", f"{env_id}: no version suffix")
    elif m.group(1) in ("0", "1", "2"):
        # [ENV] PR #7 (2026-12-07): v0/v1 now alias v3 and v2 aliases v4. A new run under an old id
        # would be confused with results trained on the old v1/v2 (base joint limits).
        new = "v4" if m.group(1) == "2" else "v3"
        add("env id", "FAIL", f"{env_id} is an alias of {new} since the base-limit env change; use -{new}")
    else:
        add("env id", "PASS", env_id)

    add("limit guard", "PASS" if limit_guard != "off" else "WARN",
        f"--limit-guard {limit_guard}" + ("" if limit_guard != "off" else
                                          ": the policy may learn to lean on a base joint limit"))
    if walk_guards is not None:
        off = [k for k, v in walk_guards.items() if v == "off"]
        add("walk rules", "PASS" if not off else "WARN",
            ", ".join(f"{k}={v}" for k, v in walk_guards.items())
            + ("" if not off else f": {off} off, the policy may hop / step with one finger / use non-tip contact"))
    add("frozen config", "PASS" if config_file else "WARN",
        f"from {config_file}" if config_file else "no --config; settings come from command-line defaults")
    return res


def report(results) -> bool:
    print("Preflight:")
    for r in results:
        print(f"  [{r['status']:4s}] {r['check']:13s} {r['detail']}")
    ok = not any(r["status"] == "FAIL" for r in results)
    if not ok:
        print("Preflight FAILED. Fix the items above, or pass --skip-preflight (recorded in config.json).")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--limit-guard", default="terminate")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    raise SystemExit(0 if report(run_checks(args.env, args.limit_guard, args.config, not args.no_fetch)) else 1)


if __name__ == "__main__":
    main()
