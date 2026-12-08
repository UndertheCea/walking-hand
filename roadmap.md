# Walking Hand: Project Roadmap

Team: Nicole Shen, Tien-Hao Chen, Cheng-Yi Chen
Drafted: 2026-11-13
Updated: 2026-12-07
Final deadline: TBD (fill in; phase lengths below assume about four weeks)

## Goal

Make a five-finger robotic hand walk in MuJoCo and compare controllers on the same model and test conditions:

1. Classical fixed-gait baseline (stand + walk; joint targets tracked by position-actuator PD / deferred impedance)
2. Pure RL (PPO, no tactile observations)
3. Tactile-aware RL (PPO, same architecture and actions, plus fingertip contact forces)

Question: how much does tactile feedback help learned walking when friction changes and the hand is pushed?

## Status snapshot (2026-12-02)

**Classical baseline is ready for RL to proceed.**

| Mode | Env | Controllers | Script |
| --- | --- | --- | --- |
| Planar stand / walk | `WalkingHand-v3` (v1 alias), `finger_config="2"` | `Stand2DController`, `Walk2DController` | `scripts/run_2d.py` |
| Spatial stand / walk | `WalkingHand-v4` (v2 alias; default spatial, 3F) | `Stand3DController`, `Walk3DController` | `scripts/run_3d.py` |

- Episodes in baseline scripts: **60 s** (`max_episode_steps=3000` at 50 Hz).
- Action space is always **9-D** (ring held when 2F).
- Low-level “impedance”: MuJoCo position `kp`/`kv` until Phase 1 torque actuators + Python `τ = K(q_des−q) − D q̇`.
- Residual helper exists: `scripts/train_residual_ppo.py` around `Stand3DController`.

**Next owners: Phase 3 RL** (pure + tactile PPO), then Phase 4 eval.

## Open decision: support / base

With two fingertips, single-leg swing is statically unstable in free 3D.

Decision:

- **Planar + 2 fingertips** for the locked baseline (`WalkingHand-v3` / v1 alias).
- **Spatial + 3 fingertips** for unlocked tall stand/walk (`WalkingHand-v4` / v2 alias).
- **No base rotation joint limits** (`root_pitch` / `root_roll` / `root_yaw` have no `range=`). The hand must balance on fingertips (`base_limit_frac ≈ 0`); limit torque must not act as a support (resolved 2026-12-07; see Env changelog).

Branch guidance:

- Locked planar work → `WalkingHand-v3` (or `v1`) / `run_2d.py`.
- Unlocked spatial work → `WalkingHand-v4` (or `v2`) / `run_3d.py` (do not re-run planar baselines here).

## Phases

### Phase 1: Model and environment (~1 week)

- [x] Hand model: Thing hand (`models/thing_hand/`). Each walking finger: 3 actuated joints (abd, mcp, pip); DIP coupled to PIP at 0.7.
- [x] MuJoCo 3.17.0 (Docker + local `.venv`).
- [x] Base modes: planar / spatial / free (scenes + generator).
- [x] `finger_config` `"2"` | `"3"` (always 3 motors/finger; unused fingers curled).
- [ ] Actuators: still position (`kp=8`, `kv=0.15`, ±1). Switch to torque motors for an explicit shared impedance layer (optional for RL start; keep limits identical across controllers).
- [x] Fingertip touch sensors; settable floor friction; Gymnasium env with friction/push randomization.
- [x] Tall `stand` keyframe (~10 cm palm).
- [x] Env API stable enough for RL: obs/action/info documented in README.

### Phase 2: Classical planar baseline — **done**

- [x] `Stand2DController` (`walking_hand/baseline/stand2d.py`) — lean / gyro PD.
- [x] `Walk2DController` (`walking_hand/baseline/walk2d.py`) — elevated IK, index/middle alternating.
- [x] `FingerIK` (`finger_ik.py`).
- [x] Impedance deferred; position actuators as PD tracker.
- [x] Eval: `python scripts/run_2d.py` (`--mode stand|walk`, `--push`, `--sweep`, `--render`).
- [x] No tactile in classical controllers.

### Phase 2b: Classical spatial baseline — **done enough for RL**

- [x] `Stand3DController` (`stand3d.py`) — lean + CoM / Jacobian / height / yaw assists.
- [x] `Walk3DController` (`walk3d.py`) — force-MPC + Bézier tripod (`force_mpc.py`).
- [x] `python scripts/run_3d.py` (`--mode stand|walk`, `--push`, `--sweep`, `--render`).
- [x] Tall palm target (~10 cm); palm drag = failure for spatial eval.
- [ ] Spatial stand still fragile under large roll; residual RL / gain tuning can improve.
- [ ] Spatial walk forward speed still modest; OK as baseline reference.

### Phase 3: RL training (~1.5 weeks) — **handoff**

- [ ] PPO from Stable-Baselines3 with parallel CPU envs.
- [ ] Pure RL on `WalkingHand-v2` (and optionally v1 for planar comparison).
- [ ] Tactile RL on `WalkingHandTactile-v2` / `v1` — same architecture/actions; only obs differs.
- [ ] Optional: residual PPO around `Stand3DController` (`scripts/train_residual_ppo.py`).
- [ ] Actions: 9-D joint targets in [-1, 1], same limits as the classical baseline.
- [ ] Reward: start from env defaults; iterate if policies hop/drag/vibrate.
- [ ] Training randomization: friction + pushes, **identical** for pure and tactile.
- [ ] Same step budget and ≥3 seeds per policy.
- [ ] Log env id + `git rev-parse --short HEAD` with every run.

### Phase 4: Evaluation (~0.5 week)

- [ ] Conditions: nominal; friction OOD; push magnitude sweeps.
- [ ] Controllers: classical stand/walk (2D and/or 3D as agreed) + pure RL + tactile RL.
- [ ] 50–100 episodes per controller per condition; fixed eval seeds.
- [ ] Metrics: distance, speed, fall rate, tip slip, disturbance recovery.
- [ ] One script → CSV, plots, a few videos.

### Phase 5: Report and presentation (~0.5 week)

- [ ] Comparison plots across controllers.
- [ ] Failure cases.
- [ ] What tactile did / did not improve.

## Classical controller map

| File | Class | Role |
| --- | --- | --- |
| `baseline/stand2d.py` | `Stand2DController` | Planar lean PD stand |
| `baseline/stand3d.py` | `Stand3DController` | Spatial lean + task-space stand |
| `baseline/walk2d.py` | `Walk2DController` | Planar elevated IK walk |
| `baseline/walk3d.py` | `Walk3DController` | Spatial force-MPC walk |
| `baseline/finger_ik.py` | `FingerIK` | Tip IK used by both walks |
| `baseline/force_mpc.py` | `ForceMPCGains`, … | GRF allocation for 3D walk |
| `baseline/viewer_markers.py` | helpers | Optional 3D viewer overlays |

## Risks

- **Small tactile gap.** Pure RL may infer contact from tracking error; stress low friction + pushes.
- **Reward exploits.** Hop / drag / vibrate — budget reward iteration time.
- **Contact tuning.** Fix tip geometry / solver early; keep identical across controllers.
- **Unfair comparison.** Same limits, randomization, and budget for both RL policies; classical baseline on the same model.

## Suggested ownership

| Area | Owner |
| --- | --- |
| Hand model and environment | TBD |
| Classical baseline (stand/walk 2D+3D) | Nicole (current) |
| RL training and evaluation harness | TBD (Phase 3+) |

## Planned stack

Python, MuJoCo, Gymnasium, Stable-Baselines3 (PPO), NumPy, Matplotlib.

## Workflow

See `CLAUDE.md`. Never push to `main`; env changes go through `[ENV]` PRs and the changelog below; training branches rebase onto `main` after every env change.

## Env changelog

Newest first. Every env change adds an entry here (see `CLAUDE.md`, rule 3).

| Date | Env version | Change | Action for training branches |
| --- | --- | --- | --- |
| 2026-12-07 | `WalkingHand-v3` / `WalkingHandTactile-v3` (planar; v1/v0 aliases), `WalkingHand-v4` / `WalkingHandTactile-v4` (spatial; v2 aliases) | **Remove pitch-limit fake support:** drop `range=` on base rotation hinges (`root_pitch`, and spatial `root_roll`/`root_yaw`) so MuJoCo cannot supply limit torque. New tall stand keyframe from Austin `stand_test_v1_residual` candidate (pitch ≈ 0.7815, fingertip balance, `base_limit_frac≈0`). Prefer `*-v3` / `*-v4` in new work; old ids keep working as aliases. | Rebase. Retrain all PPO; retune classical Stand/Walk gains so nominal `base_limit_frac≈0`. Old matrix runs that leaned on the ±1.2 stop are unguarded exploit baselines, not final. |
| 2026-12-02 | scenes (no id bump; nominal µ=1 unchanged) | **Floor friction fix:** `priority="1"` on floor geoms so `reset(options={"friction": f})` / `friction_range` actually change tip–floor contact µ. Before: MuJoCo max-combined with tip `col` µ=1.0, so f&lt;1.0 had no effect (Austin PPO open issue). | Rebase. Any friction-randomized PPO must retrain; nominal-µ=1 runs are unchanged. |
| 2026-12-02 | docs / baseline API (no env bump) | Classical controllers renamed/split: `Stand2D`/`Walk2D`/`Stand3D`/`Walk3D`. Baseline scripts fixed at 60 s. Action always 9-D. Docs updated for RL handoff. | No retrain required for env physics. Import new controller names if wrapping residual baseline. |
| 2026-12-01 | `WalkingHand-v2`, `WalkingHandTactile-v2` (v1 unchanged) | Configurable `base_mode` (`planar` / `spatial` / `free`). `spatial` unlocks y + yaw. Scenes: `scene_spatial.xml`, `scene_free.xml`. v2 obs extras. `finger_config` 2 vs 3. | Prefer `*-v2` + explicit `base_mode` for unlocked work. |
| 2026-11-18 | `WalkingHand-v1`, `WalkingHandTactile-v1` | Remove forearm stub geom; fold stub mass into palm. | Rebase; quick stand/walk check. |
| 2026-11-17 | `WalkingHand-v1`, `WalkingHandTactile-v1` (v0 aliases kept) | Planar base; tall two-finger `stand`; open-loop hold ≥20 s, palm ~10 cm. | Rebase; retrain / retune freejoint results. |
| 2026-11-16 | `WalkingHand-v0`, `WalkingHandTactile-v0` | First version. | None (first version). |
