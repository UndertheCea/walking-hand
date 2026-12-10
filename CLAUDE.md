# Walking Hand: agent instructions

Read this before doing any work in this repo. These rules apply to every contributor and every coding agent.

## Project in one paragraph

A MuJoCo “Thing” hand (`models/thing_hand/`) walks on its fingertips. Project scope is planar 2-finger `WalkingHand-v3` (old ids `v1`/`v0` are aliases). Spatial 3-finger `WalkingHand-v4` remains in the repo and is outside the project scope. Active classical baselines are planar (`WalkingHand-v3`): tip / com / cp / wbc / force × OL/CL, params in `configs/baseline_defaults.json`. The current comparison uses metrics v10 and `configs/comparison_runs.json`, with `scripts/eval_policy.py` and `scripts/compare_app.py`. Plan, status, and env changelog: `roadmap.md`. Setup: `README.md`.

## Rules

### 1. Keep `roadmap.md` up to date

- Before starting, read `roadmap.md`, including the **Env changelog**, so you know the current env version and open decisions.
- When you finish or change work, update `roadmap.md` in the same branch: tick checkboxes, add tasks, record decisions. Keep entries short and factual.
- Do not delete other people’s tasks or notes. If something looks wrong, add a note instead.

**How to write `roadmap.md`** (required; reviewers ask for a rewrite if an edit breaks these):

The roadmap is a **status board, not a diary.** A teammate should see in two minutes what is done, what was decided, and what is next.

- Keep the structure: Current status → Key decisions → Open decisions → Phases (Done / Open / Next) → reference tables and changelogs.
- **Update in place.** Change the status row, tick the box, replace the result. Do not append dated "Update ..." blocks or run-by-run stories.
- **Decisions** get one row in the Key decisions table: date, decision, one-line reason.
- **Results:** only the current best result per milestone, as one table row or one line. Training curves, failed runs, contact counts and debugging go in the PR description or the run folder, not here.
- **No caveats** unless they change what someone should do next.
- One fact per bullet, one line if possible, two at most. No semicolon chains, no `(1) (2)` lists inside a bullet, no nested parentheses.
- Plain words first, code names only where someone needs to find the code.
- Compared numbers go in a table. Next steps go in a numbered list, one action each.
- Absolute dates only (2026-12-08), never "today" or "yesterday".
- A rule that everyone must follow goes in `CLAUDE.md` (rule 5), not in the roadmap.

### 2. Never push to `main`

- All work happens on a branch and reaches `main` through a pull request.
- Do not `git push origin main`, do not force-push `main`, and do not merge your own PR without another team member’s agreement.
- Before opening a PR, rebase onto the latest `main` (`git fetch origin && git rebase origin/main`).
- A PR can be merged only when CI is green (see **CI** below).
- After a merge, the PR branch is deleted on GitHub automatically. Clean up locally with `git switch main && git pull && git fetch --prune && git branch -d <branch>`.

### 3. Env changes get their own branch and PR

An **env change** is anything that can change what a policy sees, does, or is rewarded for, or how the simulation behaves. That includes:

- `models/thing_hand/` (XML, `build_hand.py`, scenes, keyframes, masses, gains, friction, contacts)
- `walking_hand/envs/` (observations, actions, reward, termination, reset, randomization, pushes)
- `docker/`, `requirements.txt`, `docker-compose.yml`

Anything that only changes how training or classical controllers run (PPO hyperparameters, `scripts/run_*.py`, `walking_hand/baseline/`, logging, plots) is a **training / baseline change**, not an env bump — unless you also change the env.

Rules for env changes:

1. Branch named `env/<short-topic>`, separate from training work. Do not mix env and training in one PR.
2. If behaviour changes (dynamics, obs, action, reward, termination), bump env version ids in `walking_hand/__init__.py` and update the README. Pure refactors with identical behaviour keep the version.
3. Add an **Env changelog** row in `roadmap.md`.
4. Run `docker compose run --rm mujoco python -W ignore scripts/check_env.py` and paste output in the PR.
5. Title the PR `[ENV] ...`.

### 4. Training branches follow the latest env

- Training work lives on branches named `train/<name>-<topic>`.
- After any `[ENV]` PR merges, rebase every open training branch onto `main` before training further or reporting results.
- Record env id (e.g. `WalkingHand-v2`) and the `main` / branch git hash with every saved model and results file.
- Pure RL and tactile RL must always be compared on the same env version with the same settings.

### 5. Project rules for every controller

These hold for classical, pure RL and tactile RL alike. Changing one is a team decision: record it in the roadmap's Key decisions table.

**Balance on the fingertips.** No base rotation joint may hold the hand up. `base_limit_frac` must be about 0 in nominal eval.

**What counts as walking.** Rules R1–R6, defined once in `scripts/rl_common.py` (`GaitTracker`) and used by both training and eval. Contact means floor force above 1 mN.

| Rule | Meaning | Eval threshold |
| --- | --- | --- |
| R1 no flight | At least one walking fingertip is on the floor. | No gap at all: 0 control steps (0.02 s each) with no fingertip down. |
| R2 alternation | The same finger never takes two steps in a row. A step is a touchdown after ≥ 0.06 s in the air. | No repeats. |
| R3 fingertips only | No other part of the hand touches the floor. | Zero non-fingertip load. |
| R4 no sliding | A fingertip on the floor does not slide. | Mean sliding speed ≤ 1 cm/s. |
| R5 no tapping | A lifted fingertip stays up at least 0.06 s. | ≤ 0.1 short re-contacts per second. |
| R6 balanced stance | Every walking fingertip carries its share of the weight, not one finger with the other only dabbing. | Each fingertip carries ≥ 0.6 / n of the fingertip load: 30% with 2 fingers, 20% with 3. |

`walk_rules_ok` is true only if all six pass.

**Fair comparison.**

- Pure and tactile RL use the same config file, step budget, seeds, randomization and env version. Only the observation differs.
- Training-side wrappers (training guard, residual actions) are part of the config and must be identical for both.
- Always report fall rate together with `walk_rules_ok`. A policy can avoid falling by breaking the rules.

**Eval metrics.** Any change to what `scripts/eval_policy.py` measures bumps `METRICS_VERSION` and adds a row to the roadmap's Eval metrics changelog. Results from different versions are never mixed.

**Models.** `runs/` is not in git. Keep a copy of every model named in the roadmap outside the repo.

## Classical baseline (do not regress without reason)

| Script | Env | Controllers |
| --- | --- | --- |
| `scripts/run_2d.py` | `WalkingHand-v3` | tip / com / cp / wbc / force × OL/CL (tuned JSON) |
| `scripts/eval_policy.py` | same | Fair nominal / friction / push metrics (+ optional videos) |

Params: `configs/baseline_defaults.json` via `tuned_defaults.py`. Modules: `tip_walk.py`, `com_fsm_walk.py`, `raibert_walk.py`, `wbc_walk.py`, `height_force_walk.py`, `stand2d.py`. Action space 9-D; eval episodes 60 s (`max_episode_steps=3000`). Spatial 3D classical baselines are not the active compare target.

## CI (`.github/workflows/`)

| Workflow | Runs on | What it does |
| --- | --- | --- |
| `ci.yml`, job **Model and env checks** | every PR and push to `main` | installs deps, byte-compiles, `check_joints.py`, `check_env.py` |
| `ci.yml`, job **Env change rules** | every PR | if env files changed: title must start with `[ENV]`, `roadmap.md` changed, no training mix-in |
| `ci.yml`, job **Docs rules** | every PR and push to `main` | `scripts/check_docs.py`: roadmap structure and style (rule 1); metrics version, env ids and walking-rule thresholds in the docs match the code (rules 3 and 5) |
| `docker.yml` | PRs/pushes touching Docker/requirements | builds image and runs env checks offscreen |
| `delete-merged-branch.yml` | PR merged | deletes the PR branch |

```bash
docker compose run --rm -w /workspace/models/thing_hand mujoco python check_joints.py
docker compose run --rm mujoco python -W ignore scripts/check_env.py
python scripts/check_docs.py   # no Docker needed
```

## Working in the repo

- Docker (or local `.venv` + `export PYTHONPATH=.`). Build once with `docker compose build`.
  - viewer: `docker compose up`
  - shell: `docker compose run --rm mujoco bash`
  - env checks: `docker compose run --rm mujoco python -W ignore scripts/check_env.py`
  - offscreen: add `-e MUJOCO_GL=osmesa`
- Prefer regenerating MJCF via `build_hand.py` / `generate_base_variants.py` over hand-editing XML.
- Keep large artifacts out of git (`runs/`, `logs/`, `checkpoints/`, `wandb/`, `*.zip`).
- Commit messages: short imperative subject; body says what and why.
