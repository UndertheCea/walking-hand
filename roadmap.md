# Walking Hand: Project Roadmap

Team: Nicole Shen, Tien-Hao (Austin) Chen, Cheng-Yi Chen
Drafted: 2026-11-13 · Updated: 2026-12-09
Final deadline: TBD

How to edit this file: see `CLAUDE.md`, rule 1. Project rules (walking definition, fair comparison) are in `CLAUDE.md`, rule 5. Full run logs before 2026-12-09 are in git history (`git show 1e7e2e4:roadmap.md`).

## Goal

Make a robotic hand walk on its fingertips in MuJoCo and compare three controllers on the same model and test conditions:

1. Classical fixed-gait baseline (stand + walk)
2. Pure RL (PPO, no touch sensing)
3. Tactile RL (PPO, same setup plus fingertip contact forces)

Question: how much does touch sensing help learned walking when friction changes and the hand is pushed?

## Current status

| Area | Status |
| --- | --- |
| Env | `WalkingHand-v3` (planar, 2 fingers) and `v4` (spatial, 3 fingers). Pitch-limit support removed (PR #7). |
| Classical baselines | Work on v1/v2, but they leaned on the pitch limit. Need retuning for v3/v4. |
| Pure RL, 2 fingers | v1 models still walk on v3 without retraining. Friction and push sweeps on v3 not run yet. |
| Pure RL, 3 fingers | Not started. |
| Tactile RL | Not started. |
| Evaluation | Tooling done. Final comparison not run. |

## Key decisions

| Date | Decision | Why |
| --- | --- | --- |
| 2026-12-01 | Planar + 2 fingers (v1 → v3) and spatial + 3 fingers (v2 → v4). | With 2 fingertips in 3D, lifting one leaves the hand unstable. |
| 2026-12-06 | The hand must balance on its fingertips. Joint limits may not hold it up. Done in PR #7. | Baselines rested on the pitch limit 76–99% of the time. |
| 2026-12-07 | "Walking" means passing rules R1–R5 (`CLAUDE.md`, rule 5). | Early policies hopped, lunged, or skated and still counted as moving. |
| 2026-12-07 | PPO outputs a correction around the stand pose (residual actions). | Without it, an untrained policy lifts both tips on its first step. |
| 2026-12-07 | Train in stages: stand → walk → pushes and friction. | Training to walk from scratch failed. |
| 2026-12-07 | Report fall rate together with `walk_rules_ok`. | Under pushes PPO avoids falling by breaking the rules. |
| 2026-12-08 | Old v1 models on v3 keep the old v1 stand pose as their residual base. | The v3 stand pose already includes the learned correction. |
| 2026-12-09 | Docker installs CPU-only PyTorch (`requirements-train.txt`). | The default CUDA build crashes in Docker on Apple-silicon Macs. The container has no GPU. |

## Open decisions

- Add a symmetry rule R6? The best policy limps: the middle finger is on the floor about 90% of the time.
- Who retunes the classical baselines for v3/v4, and by when?
- Switch to torque actuators? Optional.

## Phases

### Phase 1: Model and environment (done)

Done:

- Thing hand model, MuJoCo 3.17, Docker and local setup.
- Planar, spatial and free base modes. 2- or 3-finger walking.
- Fingertip touch sensors, floor friction setting, random friction and pushes.
- Stand pose that balances on the fingertips (v3/v4).

Open:

- [ ] Touch sensors may miss some fingertip contacts. Check before tactile RL.
- [ ] `check_env.py` hold test reads the wrong part of the tactile observation (see Risks).
- [ ] Optional: torque actuators.

### Phase 2: Classical baselines (done on v1/v2, retune needed)

Done:

- 2D: `Stand2DController`, `Walk2DController`, run with `scripts/run_2d.py`.
- 3D: `Stand3DController`, `Walk3DController`, run with `scripts/run_3d.py`.

Open:

- [ ] Retune all four for v3/v4 so they balance without the pitch limit and pass the walking rules.
- [ ] 3D stand is fragile under large roll. 3D walk is slow.

### Phase 3: RL training (in progress)

Done:

- Training script `scripts/train_ppo.py`: parallel envs, best-model saving, starting from an earlier run (`--init-from`).
- Pre-training check `scripts/preflight.py`: right branch, up to date with `main`, current env id.
- Training guard: ends an episode when the walking rules are broken, the palm drags, or the hand tilts past the old limits.
- Draft configs `configs/ppo_pure_v3.json` and `configs/ppo_pure_v4.json`.
- Training and eval run in Docker on Apple-silicon Macs. See README, "PPO training in Docker".
- 2-finger models trained on v1 (models are not in git):

| Model | Stage | Result on v1 | Result on v3, nominal |
| --- | --- | --- | --- |
| `stand_test_v1_residual` | Stand | Stands on its fingertips in 3/3 episodes. | Not run |
| `walk_v1_slip50` | Walk | Passes all walking rules in 3/3 episodes, 2.5–3.2 cm/s. | Not run |
| `walk_v1_push` | Pushes and friction | Best model. Passes the rules in 95% of episodes, 2.8 cm/s. Fails at pushes of 0.6 N or more. | Passes the rules in 20/20 episodes, 2.7 cm/s, no falls. |

Next:

1. Run the friction and push sweeps for `walk_v1_push` on v3.
2. Fine-tune the 2-finger models on v3.
3. Check whether the failures at 0.6 N and above come from backward pushes.
4. 3-finger stand test on v4.
5. Freeze the config. Train at least 3 seeds with the same budget.
6. Tactile RL with the same config.

### Phase 4: Evaluation (tooling done)

Done:

- `scripts/eval_policy.py`: falls, distance, fingertip slip, walking rules, push survival. Metrics version 9.
- First comparison on v1 (to be redone on v3):

| Condition | `walk_v1_push` passes rules | Walk2D passes rules |
| --- | --- | --- |
| Nominal | 95% | 0% |
| Friction 0.3–2.0 | 35–100% | not measured |
| Push 0.2–0.4 N | 55–95% | not measured |
| Push 0.6–1.2 N | 0% | not measured |

Next:

- [ ] Run all controllers on v3/v4: nominal, low and high friction, push sweep.
- [ ] 50–100 episodes per controller and condition, fixed seeds.
- [ ] One script for CSV, plots and a few videos.

### Phase 5: Report and presentation

- [ ] Comparison plots across controllers.
- [ ] Failure cases.
- [ ] What touch sensing did and did not improve.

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

- **Small tactile gap.** Pure RL may infer contact from joint tracking error. Stress-test with low friction and pushes.
- **Reward exploits.** Hopping, dragging, skating, vibrating. The walking rules catch the ones seen so far.
- **Weak backward recovery.** Fingertips reach only 1.6 cm behind the center of mass, so large backward pushes may be impossible to catch (estimate).
- **`check_env.py` hold test is wrong.** On the tactile env it reads touch values as the previous action, so it tests a random gait, not standing. Fix through an `[ENV]` PR.
- **Unfair comparison.** See `CLAUDE.md`, rule 5.

## Ownership

| Area | Owner |
| --- | --- |
| Hand model and environment | TBD |
| Classical baselines | Nicole |
| Pure RL and evaluation | Tien-Hao (Austin) Chen |
| Tactile RL | TBD |

## Eval metrics changelog

`scripts/eval_policy.py` stores `METRICS_VERSION` in every result. Results from different versions are not comparable.

| Version | Date | Change |
| --- | --- | --- |
| v1 | 2026-11-19 | First version. |
| v2 | 2026-12-05 | Slip measured at the contact point, so rolling no longer counts as slip. |
| v3 | 2026-12-05 | Pushes every 3–5 s, front/back only on planar envs. |
| v4 | 2026-12-06 | Recovery time removed. Push effect measured as extra drop compared with no-push periods. |
| v5 | 2026-12-06 | Extra drop averaged over survived pushes only. |
| v6 | 2026-12-06 | Added how often the base rests on a joint limit. |
| v7 | 2026-12-06 | Added walking rules R1–R3. |
| v8 | 2026-12-07 | Added R4 (no sliding) and R5 (no tapping). |
| v9 | 2026-12-07 | R5 allows up to 0.1 short re-contacts per second. |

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
