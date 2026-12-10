# Walking Hand

Make a five-finger robotic hand walk in MuJoCo. Classical **walk** baselines (OL/CL) compare against PPO on the same env. Plan and status: [roadmap.md](roadmap.md).

## What's new for teammates (2026-12-09)

Pull branch `train/nicole-baselines` (or whatever PR merges this) to get:

| What | Where | In git? |
| --- | --- | --- |
| **Tuned planar params** (all 10 OL/CL profiles) | [`configs/baseline_defaults.json`](configs/baseline_defaults.json) | **Yes — commit this** |
| Loader / builders | `walking_hand/baseline/tuned_defaults.py`, `tip_walk.py`, `com_fsm_walk.py`, `raibert_walk.py`, `wbc_walk.py`, `height_force_walk.py` | Yes |
| Fair eval harness | `scripts/eval_policy.py` (metrics v10); friction videos too when `--video > 0` | Yes |
| Compare UI | `scripts/compare_app.py` + `requirements-viz.txt` | Yes |
| Batch 20-ep robustness | `scripts/run_baseline_robustness.py` | Yes |
| Record condition videos | `scripts/record_compare_videos.py` → `runs/compare_videos/` | Script yes; **mp4s no** |
| Local eval CSVs / demo videos | `runs/baseline_results/`, `runs/walk_v1_*/` | **No** (`runs/` gitignored) |

**To reproduce a tuned baseline after pull:**

```bash
export PYTHONPATH=.
source .venv/bin/activate
mjpython scripts/run_2d.py --strategy tip --controller cl --render
# or fair metrics:
python scripts/eval_policy.py --controller tip2d_cl --env WalkingHand-v3 \
  --conditions nominal friction push --episodes 20 --seed-base 1000
```

`run_2d.py` / `eval_policy.py` read **`configs/baseline_defaults.json`** via `tuned_defaults.py`. You do **not** need `runs/baseline_results/*/params.json` for the parameters.

**Compare UI (needs local `runs/` evals):**

```bash
pip install -r requirements-viz.txt
streamlit run scripts/compare_app.py
```

Sessions: **1. Overview** (method checkboxes + Nominal/Friction/Push charts) · **2. Videos** (condition-matched mp4s from `runs/compare_videos/` when recorded).

## Controllers (classical walk baselines)

**Active comparison target: planar only** (`WalkingHand-v3`, 2 walking fingers). Five strategies × OL/CL = **10 tuned controllers**:

| Strategy | Controllers | Notes |
| --- | --- | --- |
| **tip** | `tip2d_ol` / `tip2d_cl` | Clocked tip-IK |
| **com** | `com2d_ol` / `com2d_cl` | CoM-support FSM + foothold IK |
| **cp** | `cp2d_ol` / `cp2d_cl` | Raibert / CP-style |
| **wbc** | `wbc2d_ol` / `wbc2d_cl` | Whole-body style walk |
| **force** | `force2d_ol` / `force2d_cl` | Height / force walk |

CL uses lean / recover helpers (`Stand2D`). Spatial / `*3d_*` baselines were **dropped** (failed tuning gates). Script: `scripts/run_2d.py --strategy tip|com|cp|wbc|force`.

**Tuning bar:** fall rate ≤ 30%, mean forward ≥ 5 cm / 60 s. Fair vs PPO: **20 episodes**, `seed_base=1000`, conditions `nominal` / `friction` / `push` (see `runs/baseline_results/robustness/` locally).

**Impedance:** high-level controllers output joint targets `q_des`. Low-level tracking is MuJoCo position actuators (`kp=8`, `kv=0.15`).

```bash
export PYTHONPATH=.
source .venv/bin/activate

python scripts/eval_policy.py --controller tip2d_cl --env WalkingHand-v3 --conditions nominal --episodes 5
python scripts/run_2d.py --strategy com --controller ol --seeds 5
```

## For RL teammates (Phase 3)

Classical walk baselines above are the comparison target. Suggested next work:

1. **Pure PPO** on `WalkingHand-v3` (planar; matches current baselines) and/or `WalkingHand-v4` (spatial).
2. **Tactile PPO** on `WalkingHandTactile-v3` / `v4`.
3. Optional **residual PPO** around stand: `scripts/train_residual_ppo.py`.

Shared rules (see `CLAUDE.md` / `AGENTS.md`):

- Same env version, limits, friction/push randomization for fair compares.
- Training branches: `train/<name>-<topic>`; rebase after any `[ENV]` merge.
- Keep checkpoints out of git (`runs/` is gitignored).
- Record env id + git hash with every result.

Existing planar PPO runs (local only): `walk_v1_slip30` → `walk_v1_slip50` → `walk_v1_push` (slip penalty curriculum, then push DR). Skip `stand_test_*` for walk comparisons.

```bash
pip install stable-baselines3
python scripts/train_residual_ppo.py --base-mode spatial --timesteps 100000 --out runs/residual_ppo
```

### PPO training in Docker

The image only has the env libraries (`requirements.txt`); install the training libraries in each new container. On Linux this installs CPU-only torch: the default PyPI (CUDA) build segfaults in Docker on Apple-silicon Macs, and the container has no GPU anyway.

```bash
docker compose run --rm -e MUJOCO_GL=osmesa mujoco bash
pip install -r requirements-train.txt          # ~1 min; once per container
python scripts/train_ppo.py --config configs/ppo_pure_v3.json --name my_run
python scripts/eval_policy.py --run runs/my_run
```

`runs/` is inside the mounted repo, so models and logs stay on the host after the container exits.

**macOS notes.** If `docker` is not found, Docker Desktop's CLI is in `~/.docker/bin` (add it to `PATH`, or enable it under Docker Desktop → Settings → Advanced). `docker compose up` (the viewer) needs WSLg/X11 and does not work on macOS; for a live viewer run MuJoCo natively with `mjpython`, e.g. `mjpython scripts/view.py models/thing_hand/scene.xml`.

## Repository layout

```
docker/                      MuJoCo 3.17.0 image + viewer
models/thing_hand/           Thing hand MJCF (planar / spatial / free)
walking_hand/
  envs/                      Gymnasium ThingHandWalkEnv
  baseline/
    tip_walk.py / com_fsm_walk.py / raibert_walk.py / wbc_walk.py
    height_force_walk.py     force strategy
    tuned_defaults.py        loads configs/baseline_defaults.json
    stand2d.py / stand3d.py  lean helpers / residual stand
scripts/                     See scripts/README.md
configs/baseline_defaults.json   ★ Tuned planar OL/CL params (commit this)
runs/                        Local only (gitignored): evals, videos, PPO zips
roadmap.md                   Plan, phases, env changelog
CLAUDE.md / AGENTS.md        Contributor / agent workflow
```

## Gymnasium environments

```python
import gymnasium as gym
import walking_hand  # registers envs

env = gym.make("WalkingHand-v3")                         # planar, finger_config=2 (v1 alias)
env = gym.make("WalkingHand-v4")                         # spatial (default), 3 fingers (v2 alias)
env = gym.make("WalkingHandTactile-v4")                   # + fingertip touch
env = gym.make("WalkingHand-v4", base_mode="spatial", max_episode_steps=3000)
```

| | |
| --- | --- |
| Action | **9** values in [-1, 1] → position actuators (index/middle/ring × abd, mcp, pip). With `finger_config="2"`, ring actuators are held at the curled pose. 50 Hz (`frame_skip=10` × 2 ms). |
| Obs v1 | `2n + 10 + n` with `n=9` → **37**: q(9), qd(9), g_palm(3), gyro(3), v_palm(3), height(1), prev_action(9) |
| Obs v2 | v1 + **7** → **44**: roll/pitch(2), CoM−support xy(2), contact flags(3) |
| Tactile | + touch channels (`log1p` fingertip forces); `WalkingHandTactile-v2` obs **47** |
| Reward (v1) | `20·vx + 0.05 alive − 1e-3·Σtorque² − 1e-2·Σ(Δaction)² − 0.1·(1 − upright)` |
| Reward (v2 extras) | lateral vel, angvel, CoM-lateral, height track, contact, palm-drag (enabled on v2 defaults) |
| Termination | palm height &lt; 3 cm, or `upright &lt; 0.3` |
| Truncation default | 1000 steps (20 s); baseline scripts override to **3000** (60 s) |
| Start | `stand` keyframe + small joint noise |

Useful `gym.make` kwargs: `base_mode`, `finger_config` (`"2"`/`"3"`), `friction_range`, `push_force_range`, `push_axis`, `max_episode_steps`, `render_mode`.

```bash
docker compose run --rm mujoco python -W ignore scripts/check_env.py
```

## Assumptions

- DIP passively coupled at 0.7·PIP.
- Position actuators stand in for the impedance layer until torque motors land.
- Palm mass: 0.226 kg (2F) / 0.280 kg (3F).
- Tall palm (~10 cm) is success; palm-on-floor crouch / drag counts as failure for spatial eval.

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

Frame: +x walk direction, +y thumb side, +z back of hand. Regenerate planar with `build_hand.py`, then run `generate_base_variants.py`.
