# Walking Hand

Make a five-finger robotic hand walk in MuJoCo. Classical walk baselines compare against pure PPO and tactile PPO on the same planar environment. Plan and status: [roadmap.md](roadmap.md).

## Current progress (2026-12-10)

Branch `train/nicole-baselines` now includes `main` and the metrics-v10 comparison.

| Area | Status |
| --- | --- |
| Classical baselines | Ten planar profiles are tuned: tip, com, cp, wbc, and force, each open loop and closed loop. |
| Comparison | 14 methods, metrics v10, 20 episodes, seeds 1000–1019, 15 conditions, 4,200 episodes. |
| Videos | One seed-1000 clip per method and condition, up to 30 seconds, tracking camera. |
| Report draft | `report.tex` and `report_assets/` describe the v10 comparison. Team review is still open. |
| Scope | Planar 2-finger `WalkingHand-v3`. 3-finger walking will not be used. |
| Still open | Narrated 2–3 minute video, submission ZIP, and merge of this branch into `main`. |

Nominal result from the frozen comparison: push-trained pure PPO seed 1 travels 118.8 cm and passes R1–R6 in 20/20 episodes. TIP CL is the longest classical profile at 60.7 cm. None of the ten classical profiles passes all walking rules. Pure uses training seed 1 and tactile uses training seed 0, so this comparison does not isolate the effect of touch.

## What's new for teammates

Pull `train/nicole-baselines` to get the code. The comparison data is not in git.

| What | Where | In git? |
| --- | --- | --- |
| Tuned planar params | [`configs/baseline_defaults.json`](configs/baseline_defaults.json) | Yes |
| Comparison catalog | [`configs/comparison_runs.json`](configs/comparison_runs.json) | Yes, once committed |
| Compare UI | `scripts/compare_app.py`, `scripts/comparison_data.py`, `requirements-viz.txt` | Yes, once committed |
| Frozen v10 evaluations | `runs/comparison/evaluations/` | No |
| Frozen PPO checkpoints | `runs/comparison/checkpoints/` | No |
| 30-second clips | `runs/compare_videos/` | No |
| Report draft | `report.tex`, `report.pdf`, `report_assets/` | No, currently untracked |

To open the comparison app, copy `runs/comparison/` and `runs/compare_videos/` into the repo first.

```bash
export PYTHONPATH=.
source .venv/bin/activate
pip install -r requirements-viz.txt
streamlit run scripts/compare_app.py
```

The app reads `configs/comparison_runs.json`. Charts use 20 episodes of up to 60 seconds. Videos use one episode of up to 30 seconds and stop early after an environment fall. After copying recordings to another computer, refresh the clip index:

```bash
python scripts/record_compare_videos.py --index-only
```

To reproduce a tuned baseline:

```bash
mjpython scripts/run_2d.py --strategy tip --controller cl --render
python scripts/eval_policy.py --controller tip2d_cl --env WalkingHand-v3 \
  --conditions nominal friction push --episodes 20 --seed-base 1000
```

`run_2d.py` and `eval_policy.py` read `configs/baseline_defaults.json` via `tuned_defaults.py`.

## Controllers (classical walk baselines)

Active comparison target: planar `WalkingHand-v3`, 2 walking fingers. Five strategies × OL/CL = 10 tuned controllers.

| Strategy | Controllers | Notes |
| --- | --- | --- |
| tip | `tip2d_ol` / `tip2d_cl` | Clocked tip IK |
| com | `com2d_ol` / `com2d_cl` | Center-of-mass support state machine |
| cp | `cp2d_ol` / `cp2d_cl` | Raibert / capture-point style |
| wbc | `wbc2d_ol` / `wbc2d_cl` | Whole-body style walk |
| force | `force2d_ol` / `force2d_cl` | Height / force walk |

CL uses lean and recover helpers from `Stand2D`. Spatial 3D baselines are not used in this project. Script: `scripts/run_2d.py --strategy tip|com|cp|wbc|force`.

High-level controllers output joint targets. Low-level tracking uses MuJoCo position actuators (`kp=8`, `kv=0.15`).

## Learned controllers in the current comparison

| Checkpoint | Role |
| --- | --- |
| `pure_v3s_s1_8r4b` | Pure PPO, before push training, seed 1 |
| `pure_v3s_s1_9push` | Pure PPO, after push training, seed 1 |
| `tact_v3s_s0_8r4b` | Tactile PPO, before push training, seed 0 |
| `tact_v3s_s0_9push` | Tactile PPO, after push training, seed 0 |

These four checkpoints are the current learned comparison set. The older `walk_v1_*` runs are no longer part of the app dataset.

### PPO training in Docker

The image only has the env libraries (`requirements.txt`). Install the training libraries in each new container. On Linux this installs CPU-only torch.

```bash
docker compose run --rm -e MUJOCO_GL=osmesa mujoco bash
pip install -r requirements-train.txt
python scripts/train_ppo.py --config configs/ppo_pure_v3.json --name my_run
python scripts/eval_policy.py --run runs/my_run
```

**macOS notes.** If `docker` is not found, Docker Desktop's CLI is in `~/.docker/bin`. `docker compose up` needs WSLg/X11 and does not work on macOS. For a live viewer run MuJoCo natively with `mjpython`, for example `mjpython scripts/view.py models/thing_hand/scene.xml`.

## Repository layout

```
docker/                      MuJoCo 3.17.0 image + viewer
models/thing_hand/           Thing hand MJCF (planar / spatial / free)
walking_hand/
  envs/                      Gymnasium ThingHandWalkEnv
  baseline/                  Planar walk controllers and tuned_defaults.py
scripts/                     See scripts/README.md
configs/baseline_defaults.json
configs/comparison_runs.json
report.tex                   IEEE report draft
report_assets/               Report figures and plotted summary
runs/                        Local only: comparison data, videos, checkpoints
roadmap.md                   Plan, phases, env changelog
CLAUDE.md / AGENTS.md        Contributor / agent workflow
```

## Gymnasium environments

```python
import gymnasium as gym
import walking_hand  # registers envs

env = gym.make("WalkingHand-v3")
env = gym.make("WalkingHand-v4")
env = gym.make("WalkingHandTactile-v3")
```

| | |
| --- | --- |
| Action | 9 values in [-1, 1] mapped to position actuators. With `finger_config="2"`, ring actuators stay curled. 50 Hz. |
| Obs v1 | 37 values: q(9), qd(9), g_palm(3), gyro(3), v_palm(3), height(1), prev_action(9) |
| Tactile | Adds transformed fingertip forces |
| Termination | palm height < 3 cm, or upright < 0.3 |
| Evaluation horizon | 3000 steps (60 s). Demonstration clips use at most 1500 steps (30 s). |

```bash
docker compose run --rm mujoco python -W ignore scripts/check_env.py
```

## Assumptions

- DIP passively coupled at 0.7·PIP.
- Position actuators stand in for the impedance layer until torque motors land.
- Palm mass: 0.226 kg (2F) / 0.280 kg (3F).

## The Thing hand (`models/thing_hand/`)

| File | Contents |
| --- | --- |
| `thing_hand.xml` | planar base (slide x/z, pitch; no pitch range limit) |
| `thing_hand_spatial.xml` | xyz + yaw/pitch/roll (no base rotation limits) |
| `thing_hand_free.xml` | freejoint base |
| `scene*.xml` | floor + hand + `stand` keyframe |
| `build_hand.py` | regenerates planar XML |
| `generate_base_variants.py` | derives spatial/free from planar |
| `check_joints.py` | joint / contact / actuator checks |

Frame: +x walk direction, +y thumb side, +z back of hand.
