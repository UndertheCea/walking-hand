# Walking Hand: agent instructions

Read this before doing any work in this repo. These rules apply to every contributor and every coding agent.

The full rules are in `CLAUDE.md`. Current progress is in `roadmap.md` and `README.md`.

## Project in one paragraph

A MuJoCo “Thing” hand (`models/thing_hand/`) walks on its fingertips. Project scope is planar 2-finger `WalkingHand-v3` (old ids `v1`/`v0` are aliases). Spatial 3-finger `WalkingHand-v4` remains in the repo and is outside the project scope. Active classical baselines are planar (`WalkingHand-v3`): tip / com / cp / wbc / force × OL/CL, params in `configs/baseline_defaults.json`. The current comparison uses metrics v10, `configs/comparison_runs.json`, `scripts/eval_policy.py`, and `scripts/compare_app.py`. Plan, status, and env changelog: `roadmap.md`. Setup: `README.md`.

## Current progress

- Ten planar classical profiles are tuned and evaluated with metrics v10.
- The frozen comparison covers 14 methods: those ten profiles plus four v3 PPO checkpoints.
- Demonstration videos are up to 30 seconds and use the tracking camera.
- Comparison data lives in `runs/comparison/` and `runs/compare_videos/`. Those folders are not in git.
- The report draft is `report.tex`. Team review, the narrated video, and the submission ZIP are still open.
- Work reaches `main` through a pull request. Do not push to `main`.

## Rules

### 1. Keep `roadmap.md` up to date

- Before starting, read `roadmap.md`, including the **Env changelog**, so you know the current env version and open decisions.
- When you finish or change work, update `roadmap.md` in the same branch: tick checkboxes, add tasks, record decisions. Keep entries short and factual.
- Do not delete other people’s tasks or notes. If something looks wrong, add a note instead.
- Follow the roadmap writing rules in `CLAUDE.md`, rule 1.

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
- Record env id (e.g. `WalkingHand-v3`) and the `main` / branch git hash with every saved model and results file.
- Pure RL and tactile RL must always be compared on the same env version with the same settings.

### 5. Project rules for every controller

These hold for classical, pure RL and tactile RL alike. The walking-rule table and thresholds are in `CLAUDE.md`, rule 5.

- The hand must balance on its fingertips. `base_limit_frac` must be about 0 in nominal eval.
- Walking means passing rules R1–R6. Report fall rate together with `walk_rules_ok`.
- Any change to what `scripts/eval_policy.py` measures bumps `METRICS_VERSION`.
- `runs/` is not in git. Keep a copy of every model named in the roadmap outside the repo.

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
| `ci.yml`, job **Docs rules** | every PR and push to `main` | `scripts/check_docs.py`: roadmap structure and style, metrics version, env ids, and walking-rule thresholds |
| `docker.yml` | PRs/pushes touching Docker/requirements | builds image and runs env checks offscreen |
| `delete-merged-branch.yml` | PR merged | deletes the PR branch |

```bash
docker compose run --rm -w /workspace/models/thing_hand mujoco python check_joints.py
docker compose run --rm mujoco python -W ignore scripts/check_env.py
python scripts/check_docs.py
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
