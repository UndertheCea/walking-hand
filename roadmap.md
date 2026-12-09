# Walking Hand: Project Roadmap

Team: Nicole Shen, Tien-Hao Chen, Cheng-Yi Chen
Drafted: 2026-11-13
Updated: 2026-12-09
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

## Open decision: base pitch limit acts as a support (and the upright threshold)

On both `WalkingHand-v1` (planar) and `WalkingHand-v2` (spatial), the hand does not stand on its fingertips alone: it tips forward from the keyframe pitch (0.84 rad) onto the `root_pitch` joint limit (range ±1.2 rad, added with the planar base in `0e54521`, 2026-11-17, and copied to the spatial base in `7f6bbb2`) and leans on it. The limit supplies the balancing torque that the fingertips do not.

Evidence (main @ `a43b3f0`, one 60 s episode each, seed 1000; local diagnostic logging floor contacts per geom and joint-limit constraint forces):

| Env / controller | `root_pitch` mean | Steps on the limit | Mean limit torque | Floor load on fingertips |
| --- | --- | --- | --- | --- |
| v1 / hold | +1.195 rad | 97.0% | 57 mN·m | 100% (index 99.3%) |
| v1 / Walk2D | +1.194 rad | 76.1% | 62 mN·m | 100% (index 91.2%) |
| v2 / hold | +1.201 rad | 99.4% | 107 mN·m | 100% (3 tips) |
| v2 / Walk3D | +1.196 rad | 94.5% | 105 mN·m | 100% (index 78.0%) |

- No other part of the hand touches the floor (non-fingertip load 0%; total floor force equals the hand's weight). The extra support is the joint limit, not a hidden contact. This is why v1 can stand with one fingertip carrying 99% of the weight.
- 57–107 mN·m is the hand's weight on a 2–3 cm lever: the limit carries the balance, it is not a small correction.
- **It also causes the v2 upright terminations.** With pitch pinned near 1.2 rad, upright = cos(pitch)·cos(roll) ≈ 0.362·cos(roll), so the default `min_upright=0.3` is crossed at roll ≈ 0.57 rad. Walk3D reached roll −0.587 rad and pitch 1.22 rad before ending. `run_3d.py --mode walk --seeds 5`: survive 1/5, min palm height 9.8 cm, max |roll| 0.55 rad. `eval_policy.py` (seeds 1000–1002): all three ended by `upright` (min 0.2995–0.2998) with the palm at 9.8 cm or higher; the video shows the hand still up.
- Planar v1 has no roll, so its upright stays at the limit value (~0.37) and Walk2D survives 5/5. Its falls under 1.0–1.2 N pushes are real (`end_reason` = `palm_height`, palm at 2.8 cm).

Why it matters: every controller uses the same model, so comparisons stay fair. But policies, the baseline and any PPO policy alike, learn to walk while leaning on a limit, not to balance on fingertips. That weakens the "walking on fingertips" premise and the tactile question. Changing it later invalidates trained policies and needs a baseline retune.

Options:

1. Keep it and document it as part of the task ("wrist pitch stop"). Optionally lower `min_upright` on v2 so roll does not end episodes near the stop.
2. Widen or remove the `root_pitch` range so the hand must balance itself; retune the stand keyframe and baselines.
3. Keep the range but terminate on `max_abs_roll` / `max_abs_pitch_err` instead of `upright` (both exist, off by default).

Options 2 and 3, and any `min_upright` change, are env changes (`[ENV]` PR, new env version).

Until this is decided, pure RL does tooling and short sanity runs only; no full training runs.

Position of the pure RL owner (Austin, 2026-12-06): the joint limit must not act as a support, so option 2. The env owner is asked to remove the support and retune the stand keyframe and baselines, and baseline comparisons use the retuned baselines.

**Rule the fix must meet (same rule pure RL already trains under):**

- No base rotation joint (`root_pitch`, `root_roll`, `root_yaw`) may press on its range limit during stand or walk. Measured by `eval_policy.py` as `base_limit_frac` / `base_limit_torque_mean_Nm` (metrics v6). Target for the retuned baselines: `base_limit_frac` ≈ 0 on nominal.
- The palm may not drag on the floor (same failure definition as `run_3d.py`).
- **The hand must walk** (agreed 2026-12-06; one definition in `rl_common.GaitTracker`, shared by the training guard and `eval_policy.py`; contact = floor normal force > 1 mN on a body):
  - **R1 no flight:** at least one walking fingertip on the floor at all times. A gap of more than 1 control step (0.02 s) with none is a flight (hopping/running). One step is tolerated as contact chatter.
  - **R2 alternation:** a step = a walking fingertip touching down after at least 3 control steps (0.06 s) off the floor; the same finger may not take two steps in a row (2F: I M I M …; 3F: every step by a different finger than the last).
  - **R3 fingertips only:** no other part of the hand (middle phalanges, thumb, palm, a curled non-walking finger) carries floor load.
  - **R4 no sliding** (added 2026-12-07): a fingertip in contact does not slide. Eval: mean sliding speed of the contact point while in contact ≤ 1 cm/s (`r4_ok`). Training: `--slip-penalty` 10 × summed sliding speed (m/s) per step.
  - **R5 no tapping** (added 2026-12-07): a fingertip that leaves the floor stays off at least 0.06 s; touching down sooner is a short re-contact. Eval: at most 0.1 per s (`r5_ok`, `short_recontacts_per_s`; tolerance agreed 2026-12-07 so an occasional bounce passes and systematic tapping does not). Training: `--recontact-penalty` 0.5 per re-contact.
  - Speed above `--forward-speed-cap` (0.05 m/s) is a net loss (`--overspeed penalty`), not just unrewarded.
  - Measured by `eval_policy.py` (metrics v8): `r1_ok`…`r5_ok`, `flight_violations`, `alternation_repeat_frac`, `nontip_load_frac`, `slip_speed_in_contact_mps`, `short_recontacts_per_s`, and `walk_rules_ok` (all five). Target for the retuned baselines: `walk_rules_ok` true on nominal. Walk2D also slides (1.3–2.1 cm/s in contact) and taps (211 short re-contacts in 60 s), so it fails R4 and R5 too.
  - Current baselines do not meet R1–R2 (2026-12-06, one 60 s episode, seed 1000): Walk2D has 184 flights of 1–4 steps and 84% same-finger steps (index stays planted and is dragged, middle taps: 168 steps, index 14, middle 154); Walk3D 39% same-finger steps (index planted 95% of the time, ring does most steps).
- Until the env is fixed, pure RL enforces this on the training side with `BaseLimitGuard` (`scripts/rl_common.py`): the episode ends the first step a base rotation joint presses on its limit, the palm drags, R1 (flight) or R3 (non-fingertip contact) is broken; R2 (same finger twice) costs `--alternation-penalty` (1.0) per violation while learning and is switched to `terminate` once the policy alternates. This is a training wrapper, not an env change; tactile RL must use the same setting.

**Interim training (decided 2026-12-06):** pure RL starts training on main @ `a43b3f0` with `BaseLimitGuard` before the env fix. These runs are provisional. Once the env fix merges, the branch rebases and every reported number is re-run on the fixed env version.

Decision: _pending (env owner)_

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

- [x] PPO from Stable-Baselines3 with parallel CPU envs. _`scripts/train_ppo.py`; cluster runs via `scripts/curriculum_v3.sh` (2026-12-09)._
- [ ] Pure RL on `WalkingHand-v2` (and optionally v1 for planar comparison).
- [ ] Tactile RL on `WalkingHandTactile-v2` / `v1` — same architecture/actions; only obs differs. _2F / v3 done 2026-12-09 (3 seeds, same config and curriculum as pure; see the 2026-12-09 update); 3F / v4 not started._
- [ ] Optional: residual PPO around `Stand3DController` (`scripts/train_residual_ppo.py`).
- [ ] Actions: 9-D joint targets in [-1, 1], same limits as the classical baseline.
- [ ] Reward: start from env defaults; iterate if policies hop/drag/vibrate.
- [ ] Training randomization: friction + pushes, **identical** for pure and tactile.
- [ ] Same step budget and ≥3 seeds per policy. _2F / v3: 3 seeds each for pure and tactile, identical curriculum (2026-12-09)._
- [x] Log env id + `git rev-parse --short HEAD` with every run. _`scripts/train_ppo.py` writes env id, env kwargs, seed, git commit (+ dirty flag) and library versions to `runs/<name>/config.json`._

#### Pure RL plan (Austin, `train/austin-ppo`)

Pure RL on both 2F (`WalkingHand-v1`) and 3F (`WalkingHand-v2`), each compared with the classical baseline on the same env. Tactile RL is not in this branch; it should reuse the frozen config below so the comparison stays fair.

**Update 2026-12-09: pure and tactile RL retrained from scratch on v3, 3 seeds each (branch `train/austin-v3-tactile`, cluster runs in `/data/runs` on the `walking-hand-data` volume).**

- What had to be retrained after PR #7: everything. The pre-v3 models (`stand_test_v1_residual` → `walk_v1_push`) were lost (not on disk, not on the cluster), and they were trained around the old keyframe with the pitch limit present. Nothing reported under "Status at end of 2026-12-07" or the Phase 4 tables applies to v3.
- Residual base: `reset` (`ppo_pure_v3.json`). Holding the v3 keyframe with zero residual stands 60 s on v3; the old `v1_stand` base tips over after 9 s (`guard_end` tilt). `v1_stand` was only needed to continue the lost models.
- Tactile RL = `WalkingHandTactile-v3`, the same config file, only `--env` differs. In 2F the ring touch value is always 0 (ring curled; R3 ends any episode where it touches), so the policy effectively senses index and middle only. Touch sensors match distal floor contact on v3: in 6000 checked steps every index/middle distal floor contact > 1 mN also read > 1 mN on the touch sensor, with no false positives (closes the Phase 4 "touch sensor may miss distal contacts" item for v3).
- Recipe: `scripts/curriculum_v3.sh ENV PREFIX SEED OUT` (resumable; k8s Job template in the local `k8s/` folder): 1stand 0.5M → 2walk10 2M → 3walk20 → 4walk30 → 5walk40 → 6walk50 (1.5M each, number = `slip_penalty`) → 7r4 2M → 8r4b 2M → 9push 2M (pushes 0.2–0.8 N, friction 0.3–1.5), then `eval_policy.py` (20 episodes × 60 s per condition value: nominal, friction, push; metrics v9). About 13M steps, 1.5–2.5 h per seed on 9 CPUs. Identical for pure and tactile; runs `pure_v3e_s{0,1,2}_*` and `tact_v3e_s{0,1,2}_*`, last commit `838f083`.
- Failures on the way (all training side; the env is unchanged):
  1. Stand with the full config: with `slip_penalty` 50 from the first step, exploration noise made every step cost about −1.8, so PPO learned to end episodes after 2 steps. Fix: no R4/R5 penalties in the stand stage (as the pre-v3 stand test).
  2. Walk, slip 10 → 30: standing still earned +0.97 per step, the walk10 policies +0.07 (pure) / −0.50 (tactile); tactile walk30 stopped walking. Fix: `--stall-penalty` (new): reward −= 2 per step while the 1 s mean forward speed is below 1 cm/s, `alive_bonus` 2 (standing earns ~0), and `slip_penalty` in steps of 10.
  3. `forward_reward_weight` 40 (tried for 2) and the stall penalty alone both gave the skating exploit (0.2 steps/s, 21–24 short re-contacts/s). Fix: `recontact_penalty` 0.5 → 5 (skating −0.42 per step, walking +0.9–1.8).
  4. With the 2.0 R2 penalty, tactile gave up alternation as `slip_penalty` rose (same-finger steps 2% → 23%). Fix: R2 `terminate` from walk30 on (the plan in the stage-2 notes).
  5. R4 plateau at ~1.4 cm/s sliding in contact: one finger is planted, the other is lightly loaded and skids (~3 cm/s while in contact). Fix: R4 hinge `--slip-excess-penalty` (new, per tip, slip above 0.8 cm/s): 7r4 at 50, then 8r4b at 100 (at 50 every seed sat at the limit, tactile on the fast side: median sliding in contact pure 0.81–0.88 cm/s, tactile 0.90–1.27).
- Before pushes (`*_8r4b`, 20 nominal episodes): `walk_rules_ok` pure 20 / 15 / 17 of 20 (s0/s1/s2; 1.77 / 1.58 / 1.30 m per 60 s), tactile 8 / 19 / 20 of 20 (0.88 / 1.71 / 2.29 m). Tactile s0 gets stuck standing on the index finger in 8 of 20 episodes; it has lagged since its walk stages.
- Final models (`*_9push`, full eval; `walk_rules_ok` / falls / distance in 60 s):

  | Condition | pure s0 | pure s1 | pure s2 | tactile s0 | tactile s1 | tactile s2 |
  | --- | --- | --- | --- | --- | --- | --- |
  | nominal | 95% / 0% / 1.39 m | 90% / 0% / 1.32 m | 95% / 0% / 1.19 m | 65% / 0% / 1.18 m | 70% / 0% / 1.34 m | 90% / 0% / 1.87 m |
  | friction 0.1 | 0% / 10% / −2.25 m | 0% / 100% / −0.02 m | 0% / 100% / 0.02 m | 30% / 0% / 0.43 m | 0% / 30% / −0.22 m | 0% / 100% / 0.01 m |
  | friction 0.2 | 0% / 0% / −1.50 m | 0% / 95% / 0.00 m | 5% / 100% / 0.02 m | 75% / 0% / 0.49 m | 0% / 80% / −0.36 m | 0% / 100% / 0.02 m |
  | friction 0.3 | 0% / 0% / 0.25 m | 5% / 40% / 0.44 m | 15% / 0% / 0.61 m | 85% / 0% / 0.57 m | 55% / 0% / 0.83 m | 40% / 20% / 0.53 m |
  | friction 0.5 | 100% / 0% / 0.77 m | 85% / 5% / 0.92 m | 100% / 0% / 0.96 m | 85% / 0% / 0.68 m | 100% / 0% / 0.79 m | 90% / 0% / 0.92 m |
  | friction 2.0 | 90% / 0% / 1.38 m | 60% / 0% / 1.16 m | 75% / 0% / 1.30 m | 40% / 0% / 1.34 m | 30% / 0% / 1.19 m | 0% / 0% / 2.18 m |
  | push 0.4 N | 70% / 0% / 1.30 m | 45% / 5% / 1.32 m | 60% / 0% / 1.00 m | 25% / 50% / 0.62 m | 0% / 5% / 0.41 m | 60% / 0% / 1.86 m |
  | push 0.6 N | 10% / 0% / 0.74 m | 0% / 5% / 0.81 m | 10% / 0% / 0.50 m | 35% / 90% / 0.30 m | 0% / 0% / 0.20 m | 10% / 0% / 1.66 m |
  | push 0.8 N | 0% / 0% / 0.25 m | 0% / 10% / 0.35 m | 0% / 0% / 0.15 m | 35% / 90% / 0.15 m | 0% / 5% / 0.15 m | 0% / 0% / 0.76 m |
  | push 1.2 N | 0% / 0% / 0.18 m | 25% / 55% / 0.11 m | 0% / 30% / 0.09 m | 20% / 75% / 0.07 m | 5% / 60% / 0.10 m | 0% / 25% / 0.22 m |

- Reading: pure and tactile RL both walk on v3 by the five walking rules without the pitch limit, with no falls on nominal and friction ≥ 0.5 (mean nominal `walk_rules_ok`: pure 93%, tactile 75%; tactile s2 is the fastest policy, 1.87 m). Seed spread is larger than the pure–tactile difference in most conditions: at friction 0.1–0.3 tactile s0 keeps walking by the rules where every pure seed falls or slides backward, but tactile s2 falls like pure s1/s2; under 0.6 N pushes tactile s2 keeps walking 1.66 m while tactile s0 falls 90%. So no tactile effect can be claimed from 3 seeds; aggregate with `run_matrix.py` and add seeds before reporting. Under pushes ≥ 0.6 N every policy stops walking by the rules (mostly R3: non-fingertip contact); on v3 a fall is real (no pitch stop). The push stage costs speed on nominal (e.g. pure s0 1.77 → 1.39 m, tactile s2 2.29 → 1.87 m).
- Earlier runs on the volume, kept for the record: `*_v3_*` (failed stand), `*_v3b_*` (no stall penalty, slip 10 → 30 → 50), `*_v3c_*`/`*_v3d_*` (skating), `*_v3e_s*_8push` (push from 7r4, hinge 50), `tact_v3e_s0_7r4b` (7r4 + 3M), `*_r2penalty`/`*_unfinished_*` (stopped stages).
- Not done: the classical baselines are not yet retuned for v3 (no Walk2D comparison on v3); 3F / v4 not started; `configs/ppo_pure_v3.json` still a draft (freeze it with this recipe before the final comparison); `run_matrix.py` aggregation over seeds.

**Update 2026-12-08: rebased onto the base-limit env fix ([ENV] PR #7, `WalkingHand-v3`/`v4`).**

- What PR #7 changes for the 2F models: (1) no `root_pitch` limit: our policies never used it (`base_limit_frac` 0 in nominal eval), but large pushes (≥ 0.6 N) may have been caught by it; (2) the planar stand keyframe is now the pose `stand_test_v1_residual` learned. The ring entries of the new keyframe do not matter in 2F (the env locks the ring to its curl pose every step); v4's finger pose is unchanged.
- Problem found: `ResidualAction` used the reset pose as its base, so on v3 every planar model would add its learned stand correction twice (middle MCP +0.10 rad = 35% of the residual range, index MCP +0.05 rad = 17%).
- Fix (training side, no env change): `--residual-base v1_stand` pins the base to the pre-v3 planar keyframe (`rl_common.V1_STAND_CTRL`); checked: identical to the old v1 base (max diff 0.0). Saved runs without a `residual_base` key are read as `v1_stand` (planar) / `reset` (spatial) by `eval_policy.py` and `--init-from`. `configs/ppo_pure_v3.json` uses `v1_stand`; `ppo_pure_v4.json` uses `reset`.
- `BaseLimitGuard` now also ends the episode when `|root_pitch|` ≥ 1.2 or `|root_roll|` ≥ 0.8 (the old ranges; `guard_end="tilt"`), so the training signal on v3/v4 matches the base-limit termination on v1/v2.
- Env ids: configs renamed `ppo_pure_v1/v2.json` → `ppo_pure_v3/v4.json`; defaults in `train_ppo.py`, `eval_policy.py`, `run_matrix.py` moved to v3/v4; preflight FAILs on the `v0`/`v1`/`v2` aliases so new runs are never confused with the old v1/v2 results. `--init-from` accepts a v1 run on v3 (same env family) and refuses a different residual base.
- Next: models are not in this checkout (`runs/` empty); copy them back, eval `walk_v1_push` on v3 with the pinned base, then fine-tune on v3 with `--init-from`. Results below stay labelled as old v1 (with limit).

**Status at end of 2026-12-07** (provisional: main @ `a43b3f0`, pitch limit still in the env, enforced away by the training guard):

- Best 2F model: `runs/walk_v1_push` (stand → walk → pushes curriculum, residual actions, walking rules R0–R5). Nominal: meets all walking rules in 95% of 60 s episodes at ~2.8 cm/s (Walk2D 0%, 1.2 cm/s, leaning on the limit). Robust across friction 0.3–2.0 and pushes up to 0.4 N. Fails the rules under pushes ≥ 0.6 N, likely because backward pushes need a step beyond the 1.6 cm backward reach (unverified).
- Previous milestones kept for comparison: `stand_test_v1_residual` (stand), `walk_v1_slip50` (first model meeting all rules, no push training). Models are not in git (`runs/` is ignored); keep a copy outside the repo.
- Open: limp (middle finger in contact ~90% of the time); pushes ≥ 0.6 N; verify the backward-reach explanation by splitting push outcomes by direction; 3F / v2 not started; `run_matrix.py` not yet run on v1/v2; configs still drafts.
- Waiting on the env owner: remove the pitch-limit support and retune keyframe and baselines to the walking rules (see "Open decision: base pitch limit"). A message summarising this was drafted on 2026-12-07; send it if not done. _Done 2026-12-07 in [ENV] PR #7 (v3/v4); baselines still to be retuned._
- Next: (1) push-direction check; (2) decide on a symmetry rule R6 and on longer push training; (3) 3F / v2 stand test; (4) after the env fix, rebase and rerun everything reported here; (5) update the PR description (still the 2026-11-19 text).

Tooling:

- [x] `scripts/train_ppo.py`: SB3 PPO, parallel envs, VecNormalize, best-model eval, checkpoints, TensorBoard. Smoke-tested on old v0 (2026-11-19); used for every v1 run since 2026-12-06 (9-D actions), incl. `--config`, `--init-from`, guard and residual options.
- [ ] `scripts/run_matrix.py`: same settings for every policy and seed, `comparison.csv/png`. _`--policies pure|tactile|both` added 2026-12-06; pending a run._
- [x] `scripts/preflight.py`, called by `train_ppo.py`: refuse or warn unless on a `train/` branch rebased onto latest `origin/main`, no env files changed on the branch, clean working tree, and a current env id (not the `v0` alias). _Written 2026-12-06: FAIL = not on `train/`, env files changed, `v0` id; WARN = behind `origin/main`, dirty tree, guard off, walking rules off, no `--config`. Results saved in `config.json["preflight"]`; `--skip-preflight` is recorded. Runs before every training since 2026-12-06._
- [ ] Frozen training config `configs/ppo_pure_<env>.json` (PPO settings, reward weights, randomization, budget), reused unchanged by tactile RL. _Drafts `configs/ppo_pure_v1.json` / `ppo_pure_v2.json` added 2026-12-06 (`train_ppo.py --config`; command-line overrides are recorded in `config.json`). 2026-12-07: walking rules on, `residual_scale` 0.3, `alive_bonus` 1.0, `forward_speed_cap` 0.05, `alternation_penalty` 2.0. Freeze after the v1 walking run. 2026-12-08: renamed to `ppo_pure_v3.json` / `ppo_pure_v4.json` (env v3/v4) with `residual_base` added; freeze after the v3 walking run._
- [x] Anti-exploit guard `BaseLimitGuard` (training only): episode ends when a base rotation joint presses on its limit or the palm drags. _Written 2026-12-06, default on. First v1 run hung at the first evaluation (~98k steps): the guard was added via `make_vec_env(wrapper_class=...)`, which puts it outside SB3's Monitor, so guard-ended episodes were never recorded (EvalCallback waited forever; `rollout/ep_len_mean` ignored them). Fixed the same day with `GuardedEnv` (guard inside Monitor); confirmed on a toy env. Pending a run._
- [x] First v1 sanity run (2026-12-06, 500k steps, limit + palm-drag guard only): the policy **hopped on the middle fingertip** at 0.49 m/s (40× Walk2D): 62% of steps with no fingertip contact, 843 flights (mostly 2–5 steps, longest 0.14 s), 208 of 211 steps by the middle finger, 9.4% of floor load on the middle phalanx and thumb, mean floor force 13% above body weight (landing impacts). It never leaned on the limit. Led to walking rules R1–R3 in the guard; rerun pending.
- [x] Second v1 run (2026-12-07, walking rules R1–R3 on): the policy **lunged and died**: episodes of 13–16 steps (0.3 s) at 0.23 m/s, ended by flight 56–61% and base limit 26–30%. Cause: forward reward (20 × speed ≈ +4.6 per step) dwarfs `alive_bonus` (0.05) and termination costs nothing.
- [x] Stand test (2026-12-07, `forward_reward_weight=0`, `alive_bonus=1.0`, no pushes): could not stand either; episodes 2.8 steps at the start, ~19 after 500k steps (eval 38), ended by flight 70% and palm drag 20%.
- [x] Balance feasibility check (2026-12-07, local diagnostic on v1): stepping-in-place balance is physically possible. Fall time scale τ = √(h/g) = 95 ms (CoM 8.9 cm above the tips); control step 20 ms = 0.21 τ; a fingertip moves 1 cm in 12–30 ms (0.1–0.3 τ) and 90% of a step in 56–72 ms (0.6–0.8 τ); floor-level reach in front of the CoM up to 5.7 cm (index) / 7.4 cm (middle); behind the CoM only the middle finger reaches, 1.6 cm, so backward falls are hard to catch. The stand keyframe has the CoM between the tips (index 1.5 cm ahead, middle 0.9 cm behind) and the hold pose drifts onto the pitch limit slowly (not within 3 s), not at once.
- [x] Cause of the failed stand test: the env maps action 0 to the middle of every joint range (`ctrl = lo + (a + 1)/2 · (hi − lo)`), not to the stand pose, so an untrained policy lifts both tips on its first step and R1 ends the episode. Fix: `ResidualAction` (training side, `--residual-scale`, 0.3 in the configs): env action = clip(stand + scale · policy, −1, 1); zero output holds the pose. Same idea as `scripts/train_residual_ppo.py`; recorded in `config.json` and applied by `eval_policy.py` for such runs.
- [x] Stand test with `ResidualAction` (2026-12-07, `runs/stand_test_v1_residual`, 500k steps, `forward_reward_weight=0`, `alive_bonus=1.0`, no pushes): **the hand stands on its fingertips without the pitch limit.** Deterministic eval, 3 × 60 s: all survive, `walk_rules_ok` true, both tips in contact 100% of the time (middle 63% / index 37% of the load), no steps, no flight, `base_limit_frac` 0, pitch ≈ 0.77 rad (limit 1.2), slip < 1 cm, drift < 0.6 cm. The keyframe (pitch 0.84) creeps onto the limit; this nearby pose does not. Its joint targets are a candidate stand keyframe for the env fix: read out 2026-12-07 with a local helper into `runs/stand_test_v1_residual/stand_pose.json` (not in git): `root_pitch` 0.840 → 0.782 rad, index MCP +0.045 rad, middle MCP +0.099 rad, small PIP/DIP and middle abduction changes; both tips in contact 100%, base limit 0%, action std 0.0006 over the last second. As a keyframe: `qpos="-0.0814 0.1377 0.7815 -0.0695 0.7752 0.0896 0.0630 -0.1111 1.0952 0.1451 0.1020 -0.0000 1.4495 1.3999 0.9799"`, `ctrl="-0.0696 0.7723 0.0860 -0.1107 1.0872 0.1367 0.0000 1.4500 1.4000"`. (Training episodes were shorter, ~300 steps, because of exploration noise.)
- Known exploits to watch in every sanity run: leaning on a base joint limit (guard + `base_limit_frac`), palm drag (guard), lunging (episode length falls while reward rises), dragging/skating fingertips (`slip_per_m_walked`, videos), vibration (action-rate penalty in the env).

2F / v1:

- [ ] Sanity run (200k–1M steps): check for lunging (shorter episodes, higher reward) and dragging/skating (videos); tune reward via `--env-kwarg` only.
- Curriculum (2026-12-07): **stand → walk → pushes/friction**, each stage starting from the previous stage's best model (`train_ppo.py --init-from <run>`: loads weights and observation statistics; reward statistics start fresh; refuses a different env or `residual_scale`).
  - [x] Stage 1 stand: `runs/stand_test_v1_residual` (see below).
  - [ ] Stage 2 walk, no pushes (first attempt 2026-12-07, `runs/walk_v1_from_stand`, 2M steps from the stand model): **it moved forward, but by exploiting a gap in the walking rules, not by walking. Not the behavior we want.** Deterministic eval, 3 × 60 s: no falls, 9.0–9.6 m travelled (15–16 cm/s, ~13× Walk2D, far above the 5 cm/s cap), `walk_rules_ok` true in 2 of 3 episodes. What it does: both fingertips move in sync (each in contact exactly 66.4% of steps) and tap at high frequency, 1995 lifts of under 0.06 s per 3000 steps, while sliding: 1.31–1.35 m of fingertip slip per m travelled, sliding at 15–16 cm/s while in contact (= its forward speed), mean floor force 4.18 N vs 2.98 N body weight (impacts). Only 2 lifts were long enough to count as steps. It slips through every rule: R1 (both tips off for at most 1 step, the tolerance), R2 (lifts under 0.06 s are not steps, so alternation never triggers), R3 (fingertips only). The speed cap only removed reward above 5 cm/s, so going faster cost nothing. Lesson: `walk_rules_ok` (R1–R3) is not enough to call it walking. Fix agreed 2026-12-07: R4 no sliding, R5 no high-frequency tapping, and a penalty for speed above the cap (see the walking rules).
  - [ ] Stage 2 walk, no pushes (rerun with R4, R5 and the overspeed penalty, again from the stand model; configs updated 2026-12-07: `slip_penalty` 10, `recontact_penalty` 0.5, `overspeed` penalty):
    - Run `runs/walk_v1_r5` (2026-12-07, 2M steps from the stand model): **real alternating steps, but still sliding.** Contact check, 60 s: 207 steps, index 104 / middle 103, `I M I M …` with 0 same-finger repeats (Walk2D: 84%), flights only single steps (tolerated), no base-limit use, no non-fingertip contact, floor force = body weight (no impacts), 2.7–3.3 cm/s (2–3× Walk2D, under the cap). Eval (metrics v8, 3 × 60 s): `walk_rules_ok` false in all three: R4 fails (0.56–0.68 m slip per m travelled, 1.6–2.3 cm/s sliding in contact, so ~60% of the distance is still sliding) and R5 fails on rare bounces (0.016–0.25 per s). Limping gait: middle tip in contact 88% of the time, index 9% (middle planted and dragged, index taps), the Walk2D pattern with the fingers swapped. One of three episodes (seed 1001) barely moved (2 cm).
    - Metrics v8 check: the skating policy (`walk_v1_from_stand`) fails R4 and R5 in all 3 episodes; the stand policy passes R1–R5 in all 3.
    - Next (agreed 2026-12-07): continue 2M steps from `walk_v1_r5` with `slip_penalty` raised 10 → 30; R5 eval tolerance 0.1 per s (metrics v9).
    - Run `runs/walk_v1_slip30` (2026-12-07, 2M steps from `walk_v1_r5`, `slip_penalty` 30): **first policy to pass all five walking rules in an episode.** Eval (metrics v9, 3 × 60 s): all three walk (1.55–2.15 m, 2.6–3.6 cm/s, no falls); R1, R2, R3, R5 pass in all three; R4 passes in one (0.84 cm/s sliding in contact) and narrowly fails in two (1.04, 1.11 cm/s vs the 1 cm/s limit), so `walk_rules_ok` 1/3. Slip per m travelled 0.30–0.31 (was 0.56–0.68). Contact check, 60 s: 168 steps, index 84 / middle 84, `I M I M …`, 0 repeats, 0 short re-contacts, flights single steps only, no base-limit or non-fingertip contact. Still a limp: middle tip in contact 89–93% of the time and carries 91% of the load, index 3–6%; the middle still slides 0.40–0.49 m per minute, the index 0.08–0.15 m. The rules do not ask for symmetry, so the limp is allowed today.
    - Next (agreed 2026-12-07): option A, continue 2M steps from `walk_v1_slip30` with `slip_penalty` 30 → 50 to get R4 reliably under 1 cm/s. If the limp stays, decide whether to add a symmetry rule (R6, e.g. a cap on the difference in stance fraction between fingers); that would also go into the spec for the retuned baselines. Stage 3 (pushes, friction) waits until R4 passes reliably.
    - Run `runs/walk_v1_slip50` (2026-12-07, 2M steps from `walk_v1_slip30`, `slip_penalty` 50): **first policy that meets the walking definition in every episode.** Eval (metrics v9, `best_model`, 3 × 60 s): `walk_rules_ok` 3/3 (R1–R5 all pass), no falls, 1.49–1.95 m (2.5–3.2 cm/s, 2–2.7× Walk2D), sliding in contact 0.66–0.78 cm/s (R4 limit 1 cm/s), 0.23–0.26 m slip per m travelled, 0 short re-contacts. Contact check, 60 s: 162 steps, index 81 / middle 81, `I M I M …`, 0 repeats, flights single steps only, no base-limit or non-fingertip contact.
    - Caveats: (1) late in training it slowed down (training `x_velocity` 2.8 → 1.8 cm/s, steps 3.0 → 1.7 per s) and the 2M evaluation had one episode that barely moved, so standing still is starting to pay at `slip_penalty` 50; the reported numbers use the best checkpoint. Raising the penalty further risks a policy that stops. (2) The limp remains: middle tip in contact 89–92% and 91% of the load, index 3–5%; almost all remaining slip is the middle finger (0.35–0.39 m per minute).
    - This is a provisional result on main @ `a43b3f0` with the training-side guard (base limit still present in the env), to be rerun after the env fix. `--init-from runs/stand_test_v1_residual --push-range 0 0`, 2M steps. Reward: `alive_bonus` 1.0, `forward_reward_weight` 20 with `--forward-speed-cap 0.05` (at the cap forward reward = 1.0 per step, no more than staying alive, so a sprint or lunge never pays more than walking; 0.05 m/s ≈ 4× Walk2D), R2 penalty raised to 2.0 per same-finger step. Success: `x_velocity` toward 1–5 cm/s with long episodes, low `gait_repeat_per_step`, and `walk_rules_ok` in eval.
  - [ ] Stage 3: friction + push randomization from the stage 2 model; then switch R2 to `terminate` once the policy alternates.
- [ ] Freeze config; train ≥3 seeds with friction + push randomization and the same budget (after "Open decision: base pitch limit acts as a support").
- [ ] Evaluate against Walk2D / Stand2D with `eval_policy.py`.

3F / v2 (after "Open decision: base pitch limit acts as a support"):

- [ ] Same steps as 2F; exploratory runs only until the decision, since a threshold change invalidates trained policies.
- [ ] Evaluate against Walk3D / Stand3D.

### Phase 4: Evaluation (~0.5 week)

- First comparison (2026-12-07, provisional: main @ `a43b3f0`, base limit still in the env; metrics v9; 20 episodes × 60 s per condition value, same seeds; `walk_v1_slip50` best model vs Walk2D on v1; pushes ±x every 3–5 s):

  | Condition | PPO fall | PPO distance | PPO `walk_rules_ok` | Walk2D fall | Walk2D distance | Walk2D on pitch limit |
  | --- | --- | --- | --- | --- | --- | --- |
  | nominal | 0% | 193 cm | 75% | 0% | 70 cm | 75% |
  | friction 0.1 / 0.2 / 0.3 | 0 / 0 / 0% | −22 / 77 / 46 cm | 0 / 0 / 10% | 0 / 5 / 0% | −51 / −53 / −52 cm | 94 / 88 / 88% |
  | friction 0.5 / 0.8 | 0 / 0% | 135 / 187 cm | 30 / 70% | 0 / 0% | −31 / 28 cm | 84 / 79% |
  | friction 1.5 / 2.0 | 0 / 0% | 193 / 191 cm | 70 / 80% | 5 / 0% | 125 / 151 cm | 69 / 72% |
  | push 0.2 / 0.4 N | 0 / 0% | 194 / 168 cm | 75 / 35% | 0 / 0% | 71 / 69 cm | 76 / 75% |
  | push 0.6 / 0.8 N | 0 / 0% | 64 / 30 cm | 0 / 0% | 0 / 20% | 68 / 67 cm | 75 / 74% |
  | push 1.0 / 1.2 N | 0 / 0% | 22 / 31 cm | 0 / 0% | 60 / 65% | 39 / 35 cm | 70 / 70% |

  - Nominal: PPO walks 2.8× farther, meets the walking rules in 75% of episodes (Walk2D 0%: it fails R2, R4, R5 and leans on the pitch limit), slips 0.25 m per m vs 1.65.
  - Friction: neither falls. Walk2D slides backward at friction ≤ 0.5 while leaning on the limit; PPO keeps moving forward from 0.2 up, degrades below 0.5, and at 0.1 breaks the rules (taps and slides, 5 short re-contacts per s). PPO was trained with friction 0.3–1.5.
  - Pushes: PPO never terminates (100% of pushes survived), but from 0.6 N on it stops walking (distance 64 → 22 cm) and survives by breaking the rules, mainly R3: non-fingertip parts touch the floor in 90–100% of episodes at 0.6–1.0 N. In training the guard would end those episodes; eval measures them instead. Walk2D keeps its gait but falls 20–65% at 0.8–1.2 N. PPO has not been trained with pushes yet (stage 3).
  - So "fall rate" alone overstates PPO under pushes; report it together with `walk_rules_ok` / `r3_ok`.
- Stage 3 run `runs/walk_v1_push` (2026-12-07, 2M steps from `walk_v1_slip50`, pushes 0.2–0.8 N ±x and friction 0.3–1.5 in training). Same 20-episode eval, `walk_rules_ok` (distance):

  | Condition | `walk_v1_slip50` | `walk_v1_push` |
  | --- | --- | --- |
  | nominal | 75% (193 cm) | **95%** (165 cm) |
  | friction 0.2 / 0.3 / 0.5 | 0 / 10 / 30% | 10 / **35** / **60%** |
  | friction 0.8 / 1.5 / 2.0 | 70 / 70 / 80% | **90 / 100 / 95%** |
  | push 0.2 / 0.4 N | 75 / 35% | **95 / 55%** |
  | push 0.6 / 0.8 / 1.0 / 1.2 N | 0% each (64 / 30 / 22 / 31 cm) | 0% each (67 / 37 / 15 / 13 cm) |

  - Push training made the gait more reliable everywhere it already worked (nominal 95%, friction 0.3–2.0, pushes up to 0.4 N) at ~15% lower speed, but did not fix pushes ≥ 0.6 N: there the policy still breaks R3 (non-fingertip contact in 85–100% of episodes) and R1 (flight in 80–90%), and barely advances.
  - Likely physical limit (estimate, not yet verified): a 0.1 s push changes the hand's velocity by F·0.1 s / 0.304 kg (0.13 m/s at 0.4 N, 0.20 at 0.6 N, 0.39 at 1.2 N). With the inverted-pendulum time scale τ = 95 ms, the step needed to catch that is about Δv·τ: 1.2 cm at 0.4 N, 1.9 cm at 0.6 N, 3.7 cm at 1.2 N. Forward reach in front of the CoM is up to 5.7–7.4 cm, but behind it only 1.6 cm (middle finger). So backward pushes of about 0.6 N and more cannot be caught by a step, which matches where the rules start failing. Check: split push outcomes by push direction (the env does not report the direction yet).
- [ ] Conditions: nominal; friction OOD; push magnitude sweeps.
- [ ] Controllers: classical stand/walk (2D and/or 3D as agreed) + pure RL + tactile RL.
- [ ] 50–100 episodes per controller per condition; fixed eval seeds.
- [ ] Metrics: distance, speed, fall rate, tip slip, disturbance recovery.
  - Definitions in `eval_policy.py` (`METRICS_VERSION = 9`, recorded in every `eval_config.json`; results of different versions never merge; history in **Eval metrics changelog** below):
    - fall: env termination; `end_reason` = `upright` (palm tilted past `min_upright`) or `palm_height` (palm below `min_palm_height`).
    - distance: base x travel over the episode; speed = distance / duration.
    - tip slip: per fingertip, horizontal speed of the point on the distal body at its floor contact, integrated over control steps while that contact's normal force > 1 mN. Rolling gives zero. `slip_per_m_walked` = total slip / distance.
    - contact_frac: share of steps with touch-sensor force > 1 mN.
    - base limit: share of steps a base rotation joint presses on its range limit, and mean limit torque. Should be ≈ 0 for a hand that balances on its fingertips.
    - walking rules R1–R3 (rule list in "Open decision: base pitch limit"): `flight_violations`, `no_tip_contact_frac`, `max_flight_s`, `steps_per_s`, `alternation_repeat_frac`, `nontip_load_frac`, `walk_rules_ok`.
    - push recovery: pushes every 3–5 s (±x on planar bases). Per push: survived = no termination within 2 s after it (main metric). Severity: excess palm-height / upright drop = mean drop after survived pushes minus the same drop on no-push windows of the nominal condition. Relative measure for comparing controllers, not absolute deflection. No recovery time (see changelog v4).
- [ ] One script → CSV, plots, a few videos. _`scripts/eval_policy.py` (written Nov, adapted 2026-12-03 to 3 tips, the new baselines `stand2d`/`walk2d`/`stand3d`/`walk3d`, `--max-episode-steps` default 3000 and `--push-axis`)._
  - Baseline hookup checked 2026-12-04/05: `walk2d` on v1 3/3 survive, ~1.2 cm/s (`run_2d.py`: 5/5, 1.08 cm/s); `walk3d` on v2 3/3 terminated (`run_3d.py`: survive 1/5). Same picture from both scripts.
  - Known issues to fix before reporting numbers:
    - [x] Results overwrite: runs with different `--conditions` for the same controller and env write to the same folder and replace each other's CSVs. _Fixed 2026-12-05: results in a folder are merged (new condition values replace old ones) only when settings match; `--fresh` starts over._
    - [x] Add an `end_reason` column (upright, palm height, time limit) so threshold terminations and real falls can be told apart. _Done 2026-12-05, plus `min_palm_height_m`, `palm_drag_frac` and `end_<reason>_rate` in the summary. Confirms: Walk3D ends by `upright` at min palm height 9.8 cm; Walk2D push falls end by `palm_height` (2.8 cm)._
    - [x] Tip slip uses fingertip-site displacement while in contact, which also counts rolling (the site sits inside the distal link). Walk2D shows 0.5–3.4 m slip per m walked. Switch to contact-point tangential velocity. _Fixed 2026-12-05 (metrics v2). Hold on v1: 3.5 mm in 60 s (sanity check). Walk2D on v1: 0.9–1.4 m slip in 60 s, index 0.7–1.0 m, sliding at 1.3–2.1 cm/s while in contact, faster than it walks (~1.2 cm/s): the stance index finger is dragged, not planted. Walk3D on v2: 0.6–0.7 m per m walked._
    - [x] Touch sensor may miss distal contacts: on Walk2D the middle distal link carries > 1 mN floor contact far more often than its touch sensor reports (`contact_frac_middle` 0.13–0.22, yet 0.16–0.42 m of force-filtered slip). The 1 cm touch site may not cover where the link meets the floor. Check with a per-geom floor-contact diagnostic; matters for tactile RL. _Checked on v3 2026-12-09: every index/middle distal floor contact > 1 mN also reads > 1 mN on the touch sensor (6000 steps, hold + random motion), no false positives. Walk2D on v3 not rechecked._
    - [x] Hold on v1 stands mostly on the index tip (middle tip in contact 2.5–10% of steps) and drifts 5.6 cm in 60 s, so other parts likely touch the floor. Diagnostic: share of time each geom touches the floor. _Checked 2026-12-06: no other part touches the floor; the missing support is the `root_pitch` joint limit (see "Open decision: base pitch limit acts as a support")._
    - [x] Push recovery time is unreliable for slow, oscillating gaits: the 1 s pre-push reference speed is often ~0 and pushes every 1–3 s overlap the 2 s window. Use the nominal mean speed as reference and handle overlap. Survival after a push is fine. _Resolved 2026-12-06 (metrics v3 → v4): pushes spaced 3–5 s, ±x on planar bases; a posture-based recovery time (v3) still read 0 s at every force for Walk2D, so recovery time was dropped in v4 and replaced by excess drop over nominal windows. Walk2D on v1 (v3 run, ±x pushes): 0.2–0.8 N 45/45 pushes survived each, 1.0 and 1.2 N 29/31; falls 67% at 1.0 N (was 33% with random-direction pushes, whose y part does nothing on v1). v4 run: excess palm-height drop of survived pushes is within ±1 mm at every force (0.2–1.2 N), so for Walk2D a push either has no visible posture effect or knocks it over._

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
- **`check_env.py` hold test is wrong since the 9-D action change.** It runs on `WalkingHandTactile-v1` and uses `obs[-N_ACT:]` as the previous action, but tactile obs end with 3 touch values. The hold policy therefore sends shifted targets plus touch readings, so its "hold stand pose" line (≈1.7 m in 20 s, no falls) measures an arbitrary open-loop gait, not standing. Fix: `hold = lambda obs: env.unwrapped.prev_action.copy()`, or run it on `WalkingHand-v1`. `check_env.py` is env tooling, so the fix goes through `[ENV]`. A nonsense policy walking 8.5 cm/s without falling also suggests easy drag or skate modes exist (see "Reward exploits").
- **Unfair comparison.** Same limits, randomization, and budget for both RL policies; classical baseline on the same model.

## Suggested ownership

| Area | Owner |
| --- | --- |
| Hand model and environment | TBD |
| Classical baseline (stand/walk 2D+3D) | Nicole (current) |
| RL training and evaluation harness | Tien-Hao (Austin) Chen: pure RL + eval harness; tactile RL TBD |

## Planned stack

Python, MuJoCo, Gymnasium, Stable-Baselines3 (PPO), NumPy, Matplotlib.

## Workflow

See `CLAUDE.md`. Never push to `main`; env changes go through `[ENV]` PRs and the changelog below; training branches rebase onto `main` after every env change.

## Eval metrics changelog

`scripts/eval_policy.py` stores `METRICS_VERSION` in every `eval_config.json`. Numbers from different versions are not comparable, and the script refuses to merge them into one folder.

| Version | Date | Branch | Change | Why |
| --- | --- | --- | --- | --- |
| v1 | 2026-11-19 | `train/austin-ppo` | First version: slip from fingertip-site displacement; speed-based push recovery; pushes every 1–3 s in random horizontal directions. | — |
| v2 | 2026-12-05 | `train/austin-ppo` | Tip slip = tangential speed of the contact point on the distal link while normal force > 1 mN. | v1 counted finger rolling as slip. Result: Walk2D really drags its stance index finger (0.7–1.0 m in 60 s). |
| v3 | 2026-12-05 | `train/austin-ppo` | Push condition: pushes every 3–5 s, ±x on planar bases; posture-based recovery time replaced speed-based. | Slow gaits have near-zero, oscillating speed; 1–3 s pushes overlapped the 2 s window; y pushes do nothing on planar v1. |
| v4 | 2026-12-06 | `train/austin-ppo` | Recovery time removed; added excess palm-height / upright drop over nominal no-push windows. Push survival unchanged. | v3 recovery time read 0 s at every force for Walk2D: pushes ≤ 0.8 N stay inside the gait's own oscillation (~9–10 mm drop with or without a push). |
| v5 | 2026-12-06 | `train/austin-ppo` | Excess drop averaged over survived pushes only. | In v4 the two Walk2D falls at 1.0 and 1.2 N (~7 cm drops) made up the whole +4.6 mm excess; the 29 survived pushes had +0.6–0.7 mm. Falls are already counted by push survival. |
| v6 | 2026-12-06 | `train/austin-ppo` | Added base-limit support: `base_limit_frac`, `base_limit_torque_mean_Nm`, per-joint fractions. | Walk2D, Walk3D and the hold pose rest on the `root_pitch` limit (+1.2 rad) 76–99% of the time with 57–107 mN·m. |
| v7 | 2026-12-06 | `train/austin-ppo` | Added walking rules R1 (flight), R2 (alternation), R3 (fingertips only) and `walk_rules_ok`, via the shared `rl_common.GaitTracker`. | First PPO run hopped on one finger at 0.49 m/s; Walk2D/Walk3D drag a planted index finger instead of alternating (84% / 39% same-finger steps). |
| v8 | 2026-12-07 | `train/austin-ppo` | Added R4 (no sliding, mean contact sliding speed ≤ 1 cm/s) and R5 (no re-contact after < 0.06 s off) to `walk_rules_ok`, plus `r1_ok`…`r5_ok` and `short_recontacts_per_s`. | The stage-2 walk policy passed R1–R3 while skating: synchronous high-frequency tapping, 1.3 m slip per m, 1995 short re-contacts in 60 s. |
| v9 | 2026-12-07 | `train/austin-ppo` | R5 tolerance: `r5_ok` when short re-contacts ≤ 0.1 per s (was: none). | The alternating walk policy failed R5 on single bounces (0.016–0.25 per s); the skating policy had 33 per s. |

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
