# Walking Hand

Make a five-finger robotic hand walk in MuJoCo. Classical stand/walk baselines are done; next is RL (pure PPO and tactile PPO) on the same env. Plan and status: [roadmap.md](roadmap.md).

## Controllers (classical baseline — ready)

| | Planar / locked (`WalkingHand-v3`, v1 alias) | Spatial / unlocked (`WalkingHand-v4`, v2 alias) |
| --- | --- | --- |
| Stand | `Stand2DController` — lean / gyro PD | `Stand3DController` — lean + CoM / Jacobian / height |
| Walk | `Walk2DController` — elevated tip IK | `Walk3DController` — force-MPC + Bézier tripod |
| Script | `scripts/run_2d.py` | `scripts/run_3d.py` |
| Fingers | 2 walking (index+middle; ring curled) | 3 walking (index+middle+ring) |

Python class names cannot start with a digit; these mean 2DStand / 2DWalk / 3DStand / 3DWalk.

**Impedance:** high-level controllers output joint targets `q_des`. Low-level tracking is MuJoCo position actuators (`kp=8`, `kv=0.15`). An explicit Python impedance law is still deferred until torque actuators (see roadmap Phase 1).

```bash
export PYTHONPATH=.
source .venv/bin/activate   # or: docker compose run --rm mujoco ...

python scripts/run_2d.py                      # planar walk (default), 60 s
python scripts/run_2d.py --mode stand
python scripts/run_2d.py --mode walk --push
python scripts/run_2d.py --sweep --out runs/2d

python scripts/run_3d.py                      # spatial walk (default), 60 s
python scripts/run_3d.py --mode stand
python scripts/run_3d.py --mode walk --push --sweep
mjpython scripts/run_3d.py --render           # live viewer (macOS)

# Palm desired vs actual + CoM vs support polygon plots
python scripts/diagnose_walk.py --dim 2 --seconds 20 --out runs/diag_2d
python scripts/diagnose_walk.py --dim 3 --seconds 20 --out runs/diag_3d
```

## For RL teammates (Phase 3)

Classical baselines are stable enough to compare against. Suggested next work:

1. **Pure PPO** on `WalkingHand-v4` (spatial) and/or `WalkingHand-v3` (planar).
2. **Tactile PPO** on `WalkingHandTactile-v4` / `v3` — same policy/actions, + fingertip touch in obs.
3. Optional **residual PPO** around stand: `scripts/train_residual_ppo.py` (`Stand3DController` + residual).

Shared rules (see `CLAUDE.md`):

- Same env version, limits, friction/push randomization for both RL policies.
- Training branches: `train/<name>-<topic>`; rebase after any `[ENV]` merge.
- Keep checkpoints out of git (`runs/`, `checkpoints/`, … already gitignored).
- Record env id + git hash with every result.

```bash
# residual around Stand3D (needs stable-baselines3)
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
    stand2d.py               Stand2DController
    stand3d.py               Stand3DController (+ ResidualPolicyWrapper)
    walk2d.py                Walk2DController
    walk3d.py                Walk3DController
    finger_ik.py             Tip Jacobian IK
    force_mpc.py             CoM → tip GRFs (3D walk)
    viewer_markers.py        Optional 3D viewer overlays
scripts/
  run_2d.py / run_3d.py      Classical stand/walk eval
  diagnose_walk.py           Palm desired vs actual + CoM vs support plots
  train_residual_ppo.py      Residual PPO around Stand3D
  check_env.py / view.py / render.py
configs/3d_balance.yaml      Spatial eval defaults
roadmap.md                   Plan, phases, env changelog
CLAUDE.md                    Contributor / agent workflow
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
