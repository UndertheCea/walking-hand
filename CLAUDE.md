# Walking Hand: agent instructions

Read this before doing any work in this repo. These rules apply to every contributor and every coding agent.

## Project in one paragraph

A MuJoCo “Thing” hand (`models/thing_hand/`) walks on its fingertips. Classical baselines are implemented (`Stand2D` / `Walk2D` on planar `WalkingHand-v1`; `Stand3D` / `Walk3D` on spatial `WalkingHand-v2`). Next work is pure RL and tactile RL (PPO) on the same environments. Plan, status, and env changelog: `roadmap.md`. Setup and API: `README.md`.

## Rules

### 1. Keep `roadmap.md` up to date

- Before starting, read `roadmap.md`, including the **Env changelog**, so you know the current env version and open decisions.
- When you finish or change work, update `roadmap.md` in the same branch: tick checkboxes, add tasks, record decisions. Keep entries short and factual.
- Do not delete other people’s tasks or notes. If something looks wrong, add a note instead.

**How to write in `roadmap.md`** (required; reviewers should ask for a rewrite if an entry breaks these):

- Write for a teammate who missed the meeting. They should understand the entry in one read.
- Start each update with a **bold dated heading** and one plain-language **Summary** line: what changed and what it means for the reader.
- Then group bullets under short labels, for example: what changed, problem, fix, results, next.
- One fact per bullet, at most about 2 lines (~40 words). If it needs more, split it or use sub-bullets.
- Do not chain facts with semicolons or numbered `(1) ... (2) ...` inside one bullet.
- Use at most one parenthesis per bullet, and never nest them.
- Say what something does before naming the code. Write "the training guard ends the episode when..." rather than leading with `BaseLimitGuard`/`guard_end="tilt"`. A code name may follow so it can be found.
- Put numbers that are compared side by side in a table, not in a sentence.
- Mark anything unverified as such ("unverified", "estimate").
- Next steps go in a numbered list, one action per item.
- Use absolute dates (2026-12-08), never "today" or "yesterday".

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

## Classical baseline (do not regress without reason)

| Script | Env | Controllers |
| --- | --- | --- |
| `scripts/run_2d.py` | `WalkingHand-v1` | `Stand2DController`, `Walk2DController` |
| `scripts/run_3d.py` | `WalkingHand-v2` | `Stand3DController`, `Walk3DController` |

Modules live under `walking_hand/baseline/` (`stand2d.py`, `stand3d.py`, `walk2d.py`, `walk3d.py`, `finger_ik.py`, `force_mpc.py`). Action space is 9-D; baseline eval episodes are 60 s via `max_episode_steps=3000`.

## CI (`.github/workflows/`)

| Workflow | Runs on | What it does |
| --- | --- | --- |
| `ci.yml`, job **Model and env checks** | every PR and push to `main` | installs deps, byte-compiles, `check_joints.py`, `check_env.py` |
| `ci.yml`, job **Env change rules** | every PR | if env files changed: title must start with `[ENV]`, `roadmap.md` changed, no training mix-in |
| `docker.yml` | PRs/pushes touching Docker/requirements | builds image and runs env checks offscreen |
| `delete-merged-branch.yml` | PR merged | deletes the PR branch |

```bash
docker compose run --rm -w /workspace/models/thing_hand mujoco python check_joints.py
docker compose run --rm mujoco python -W ignore scripts/check_env.py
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
