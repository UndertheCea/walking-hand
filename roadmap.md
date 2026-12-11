# Walking Hand: Project Roadmap

Team: Nicole Shen, Tien-Hao (Austin) Chen, Cheng-Yi Chen
Drafted: 2026-11-13 · Updated: 2026-12-10
Final deadline: 2026-12-11 23:59 (course deadline)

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
| Env | Project scope is planar 2-finger `WalkingHand-v3`. Pitch-limit support removed (PR #7). |
| Classical baselines | Ten planar v3 profiles are tuned. TIP CL travels 60.7 cm nominally. None of the ten passes all walking rules. |
| Pure RL, 2 fingers | Retrained on v3 under rules R1–R6, 3 seeds. Passes all rules in 60% of nominal episodes, no falls. |
| Pure RL, 3 fingers | Not used. The project stays on planar 2-finger walking. |
| Tactile RL, 2 fingers | Retrained on v3 with the same config, 3 seeds. Passes all rules in 35–47% of nominal episodes. |
| Tactile RL, 3 fingers | Not used. The project stays on planar 2-finger walking. |
| Evaluation | Project comparison covers 14 methods and 4,200 metrics-v10 episodes. Push-trained pure PPO seed 1 passes all rules in 20/20 nominal episodes. |
| Report | Draft report and figures are ready for team review. The narrated video and submission ZIP are still open. |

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
| 2026-12-09 | Retrain v3 from scratch with the 9-stage curriculum `scripts/curriculum_v3.sh`. | The v1 models were lost and had been trained with the pitch limit. |
| 2026-12-09 | Training penalizes standing still and short re-contacts. | Without them, policies stood still or skated instead of walking. |
| 2026-12-09 | Add R6 balanced stance and drop R1's 1-step tolerance. | Every v3 policy stood on one finger and hopped through 1-step gaps while passing R1–R5. |
| 2026-12-09 | Planar classical baselines are tip, com, cp, wbc, and force, open loop and closed loop. | These are the comparison controllers on `WalkingHand-v3`. |
| 2026-12-10 | The project comparison uses metrics v10, 20 episodes, and separate 30-second clips. | Charts use the 60-second evaluations. Videos are demonstrations only. |
| 2026-12-10 | Stay on planar 2-finger `WalkingHand-v3`. Do not use 3-finger walking. | The current comparison, report, and submission use the 2-finger planar task. |

## Open decisions

- Require a double-support phase? One tactile seed hands over between fingers with no overlap, which looks like hopping.
- Switch to torque actuators? Optional.

## Phases

### Phase 1: Model and environment (done)

Done:

- Thing hand model, MuJoCo 3.17, Docker and local setup.
- Planar, spatial and free base modes. 2- or 3-finger walking.
- Fingertip touch sensors, floor friction setting, random friction and pushes.
- Stand pose that balances on the fingertips (v3/v4).

Open:

- [x] Touch sensors match fingertip floor contacts on v3, checked over 6000 steps.
- [ ] `check_env.py` hold test reads the wrong part of the tactile observation (see Risks).
- [ ] Optional: torque actuators.

### Phase 2: Classical baselines (planar tuned on v3)

Done:

- Planar v3: tip, com, cp, wbc, and force, each open loop and closed loop.
- Tuned parameters live in `configs/baseline_defaults.json`.
- Fair comparison uses metrics v10 and `scripts/compare_app.py`.
- Spatial 3D baselines are not the active comparison target.

Open:

- [ ] Spatial 3-finger walk on v4. Not planned: the project stays on planar 2-finger walking.

### Phase 3: RL training (in progress)

Done:

- Training script `scripts/train_ppo.py`: parallel envs, best-model saving, starting from an earlier run (`--init-from`).
- Pre-training check `scripts/preflight.py`: right branch, up to date with `main`, current env id.
- Training guard: ends an episode when the walking rules are broken, the palm drags, or the hand tilts past the old limits.
- Draft configs `configs/ppo_pure_v3.json` and `configs/ppo_pure_v4.json`.
- Training penalties for R6 and for every step with no fingertip down: `--stance-penalty`, `--flight-penalty`.
- 2-finger v3 models under rules R1–R6, commit `f9c66d6`, models backed up outside the repo.

| Model, share of 20 nominal episodes passing R1–R6 | s0 | s1 | s2 | Mean |
| --- | --- | --- | --- | --- |
| Pure, walk stage `pure_v3s_*_8r4b` | 45% | 75% | 60% | 60% |
| Tactile, walk stage `tact_v3s_*_8r4b` | 95% | 45% | 0% | 47% |
| Pure, after pushes `pure_v3s_*_9push` | 60% | 100% | 20% | 60% |
| Tactile, after pushes `tact_v3s_*_9push` | 95% | 10% | 0% | 35% |

- Failing seeds mostly break R6 or R4: one finger still carries most of the load, or the planted tip slides.
- Training and eval run in Docker on Apple-silicon Macs. See README, "PPO training in Docker".

Next:

1. Train 5–10 seeds each for pure and tactile to separate the tactile effect from seed spread.
2. Tighten sliding: good seeds still slide about 0.4 m per metre walked.
3. Check whether the failures at 0.6 N and above come from backward pushes.
4. 3-finger stand and walk on v4 is not planned. The project stays on planar 2-finger walking.
5. Freeze the config before the final comparison.

### Phase 4: Evaluation (tooling done)

Done:

- `scripts/eval_policy.py`: falls, distance, fingertip slip, walking rules, push survival. Metrics version 10.
- v3 pure vs tactile, 2 fingers, final `*_9push` models, 3 seeds × 20 episodes:

| Condition | Pure: passes R1–R6 / falls | Tactile: passes R1–R6 / falls |
| --- | --- | --- |
| Nominal | 55% / 0% | 35% / 2% |
| Friction 0.1 | 30% / 0% | 2% / 2% |
| Friction 0.3–2.0 | 40–68% / 0% | 28–43% / 2% |
| Push 0.2–0.4 N | 28–48% / 2–12% | 3–13% / 2% |
| Push 0.6–1.2 N | 0–7% / 55–70% | 2–12% / 2–40% |

- Under large pushes tactile rarely falls but breaks R1 and R3, so it survives by breaking the rules.
- Baseline comparison uses 20 episodes, `seed_base` 1000, and the nominal, friction, and push conditions.
- The frozen project comparison is in `runs/comparison/`: 14 methods, 4,200 episodes, metrics v10.
- All ten planar classical profiles were reevaluated: 3,000 episodes across 150 condition groups.
- Nominal classical results have no environment falls, and no episodes pass all R1–R6 rules.
- Four v3 PPO checkpoints were reevaluated: 1,200 episodes. Pure uses seed 1 and tactile uses seed 0.

| Nominal result, 20 episodes | Distance | Falls | Passes R1–R6 |
| --- | --- | --- | --- |
| TIP CL | 60.7 cm | 0/20 | 0/20 |
| Pure PPO, push-trained, seed 1 | 118.8 cm | 0/20 | 20/20 |
| Tactile PPO, push-trained, seed 0 | 103.5 cm | 1/20 | 19/20 |

- These selected checkpoints do not isolate a tactile effect.
- The comparison app loads this dataset and 210 indexed clips of up to 30 seconds.

Next:

1. Review the report draft with the team.
2. Record the narrated 2–3 minute video.
3. Pack the submission ZIP, including the local comparison data.
4. Open a pull request from `train/nicole-baselines` into `main`.

### Phase 5: Report and presentation

- [x] Comparison plots across controllers: v10 figures in `report_assets/figures/`.
- [x] Failure cases: palm support versus environmental falls discussed in `report.tex`.
- [x] What touch sensing did and did not improve: checkpoint comparison and training-seed limitation in the report draft.
- [x] Four-page IEEE report compiled and visually checked; source package includes figures and the frozen comparison summary.
- [x] Report figures from the frozen v10 data: PPO stride and failure-mode frames (Fig. 1), nominal per-rule pass heatmap (Fig. 2). Changes in `report_assets/REPORT_CHANGES.txt`.
- [ ] Team review of `report.tex`: authors, manipulation scope, class baseline coverage, and final presentation.
- [ ] Narrated 2–3 minute video and complete-work submission ZIP.

## Classical controller map

| File | Role |
| --- | --- |
| `baseline/tuned_defaults.py` | Loads `configs/baseline_defaults.json` and builds tuned walkers |
| `baseline/tip_walk.py` | Tip IK, open loop and closed loop (`tip2d_*`) |
| `baseline/com_fsm_walk.py` | Center-of-mass state machine (`com2d_*`) |
| `baseline/raibert_walk.py` | Capture-point / Raibert walk (`cp2d_*`) |
| `baseline/wbc_walk.py` | Whole-body style walk (`wbc2d_*`) |
| `baseline/height_force_walk.py` | Height and force walk (`force2d_*`) |
| `baseline/stand2d.py` / `stand3d.py` | Lean helpers and residual stand |
| `baseline/finger_ik.py` / `force_mpc.py` | Shared IK and ground-reaction helpers |

## Risks

- **Small tactile gap.** Pure RL may infer contact from joint tracking error. Stress-test with low friction and pushes.
- **Reward exploits.** Hopping, dragging, skating, vibrating. The walking rules catch the ones seen so far.
- **Weak backward recovery.** Fingertips reach only 1.6 cm behind the center of mass, so large backward pushes may be impossible to catch (estimate).
- **`check_env.py` hold test is wrong.** On the tactile env it reads touch values as the previous action, so it tests a random gait, not standing. Fix through an `[ENV]` PR.
- **Unfair comparison.** See `CLAUDE.md`, rule 5.
- **No side balance on v3.** The planar base cannot roll, so v3 results only test front-back balance. Side balance needs v4.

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
| v10 | 2026-12-09 | R1 allows no gap at all. Added R6 balanced stance, part of `walk_rules_ok`. |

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
