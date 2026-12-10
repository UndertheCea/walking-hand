#!/usr/bin/env bash
# Stand -> walk -> push curriculum on the planar v3 env, the recipe that produced walk_v1_push
# (2026-12-07), rerun from scratch on v3. Pure and tactile RL run this same file and differ only in ENV.
#
# Usage: scripts/curriculum_v3.sh ENV PREFIX SEED OUT [extra train_ppo.py flags...]
#   ENV     WalkingHand-v3 or WalkingHandTactile-v3
#   PREFIX  run-name prefix, e.g. pure_v3 -> pure_v3_s0_1stand, pure_v3_s0_2walk10, ...
#   OUT     parent folder of the run folders (runs/ locally, /data/runs on the cluster)
#   Set START_AT=<stage> (stand, walk10, walk20, walk30, walk40, walk50, r4, r4b, push) to resume after a finished stage.
#   Set EVAL_EPISODES (default 20) for the final eval_policy.py run.
#
# Stages (settings = configs/ppo_pure_v3.json plus the per-stage overrides below):
#   1stand   0.5M  forward_reward_weight=0, alive_bonus=1, no pushes, no R4/R5 or stall penalties (learn to stand on the
#                  fingertips; with slip_penalty 50 exploration noise makes every step cost ~ -1.8, so PPO
#                  learns to end episodes at once: 2026-12-09 run pure_v3_s0_1stand, 2.2-step episodes)
#   2walk10  2M    no pushes, slip_penalty 10                   (alternating steps)
#   3walk20 .. 6walk50  1.5M each, no pushes, slip_penalty 20 / 30 / 40 / 50 (R4 under 1 cm/s). Steps of
#                  10, not 10 -> 30 -> 50: a walk that still slides must keep earning more than standing (0
#                  with the stall penalty) and than dying (0); 2026-12-09 tactile walk30 collapsed into
#                  standing after the 10 -> 30 jump.
#   7r4      2M    no pushes, slip_penalty 50 + R4 hinge --slip-excess-penalty 50 (per tip, above 0.8 cm/s):
#                  the linear slip penalty stopped at ~1.4 cm/s sliding in contact (walk40 = walk50,
#                  2026-12-09 tact_v3e), R4 limit 1 cm/s; 50 keeps that gait at ~+0.5 per step (100: -0.26)
#   8r4b     2M    as 7r4 with --slip-excess-penalty 100: after 7r4 every seed sat near the R4 limit and
#                  tactile on the fast side of it (median sliding in contact, pure 0.81-0.88 cm/s, tactile
#                  0.90-1.27; 2026-12-09); at 100 the worst tactile r4 policy still earns +0.42 per step
#                  (standing ~0). (Runs *_8push = push from 7r4 with hinge 50, the recipe before this stage.)
#   9push    2M    config + R4 hinge 100: pushes 0.2-0.8 N, friction 0.3-1.5
#   All stages (from the config): R1 flight_penalty 1.0 per no-contact step and the R6 balanced-stance
#   penalty (stance_penalty 2.0); from walk30 on, also --flight-tol 0 (any no-contact step ends the
#   episode, the eval rule). Added 2026-12-09 after every 8r4b policy stood on one finger and hopped
#   (configs/ppo_pure_v3.json _why_stance).
#   From walk30 on, R2 (same finger twice) ends the episode (--alternation-guard terminate): with the
#   2.0 penalty the tactile policy traded alternation for less slip as slip_penalty rose (2026-12-09
#   tact_v3e: 2-3% same-finger steps at walk10/20, 15% at walk30, 23% at walk40).
set -euo pipefail
ENV=$1; PREFIX=$2; SEED=$3; OUT=$4; shift 4
EXTRA=("$@")
CFG=configs/ppo_pure_v3.json
EVAL_EPISODES=${EVAL_EPISODES:-20}
EVAL_FLAGS=(${EVAL_FLAGS:-})  # e.g. "--max-episode-steps 100" for a smoke test
START_AT=${START_AT:-stand}
base="${PREFIX}_s${SEED}"

started=0
stage() {  # stage <key> <name> <prev-name or -> <train_ppo.py flags...>
    local key=$1 name=$2 prev=$3; shift 3
    [[ $key == "$START_AT" ]] && started=1
    if [[ $started == 0 ]]; then echo "skip $name (START_AT=$START_AT)"; return; fi
    # Resumable (cluster pods can be evicted): a finished stage is kept, a half-finished one is moved aside.
    if [[ -f $OUT/$name/final_model.zip && -f $OUT/$name/eval_nominal/summary.csv ]]; then
        echo "skip $name (already done)"; return
    fi
    if [[ -e $OUT/$name ]]; then
        local aside="$OUT/${name}_unfinished_$(date +%Y%m%d-%H%M%S)"
        echo "moving unfinished $OUT/$name to $aside"; mv "$OUT/$name" "$aside"
    fi
    local init=()
    [[ $prev != - ]] && init=(--init-from "$OUT/$prev")
    echo "=== $name  $(date +%T)"
    python -u scripts/train_ppo.py --config "$CFG" --env "$ENV" --seed "$SEED" --out "$OUT" --name "$name" \
        ${init[@]+"${init[@]}"} "$@" ${EXTRA[@]+"${EXTRA[@]}"}
    python -u scripts/eval_policy.py --run "$OUT/$name" --conditions nominal --episodes 5 --fresh ${EVAL_FLAGS[@]+"${EVAL_FLAGS[@]}"} \
        --out "$OUT/$name/eval_nominal" | tail -n 25
}

stage stand  "${base}_1stand"  -        --total-steps 500000  --push-range 0 0 --env-kwarg forward_reward_weight=0 \
    --env-kwarg alive_bonus=1.0 --slip-penalty 0 --recontact-penalty 0 --overspeed cap --stall-penalty 0
stage walk10 "${base}_2walk10" "${base}_1stand"  --total-steps 2000000 --push-range 0 0 --slip-penalty 10
stage walk20 "${base}_3walk20" "${base}_2walk10" --total-steps 1500000 --push-range 0 0 --slip-penalty 20
stage walk30 "${base}_4walk30" "${base}_3walk20" --total-steps 1500000 --push-range 0 0 --slip-penalty 30 \
    --alternation-guard terminate --flight-tol 0
stage walk40 "${base}_5walk40" "${base}_4walk30" --total-steps 1500000 --push-range 0 0 --slip-penalty 40 \
    --alternation-guard terminate --flight-tol 0
stage walk50 "${base}_6walk50" "${base}_5walk40" --total-steps 1500000 --push-range 0 0 --slip-penalty 50 \
    --alternation-guard terminate --flight-tol 0
stage r4     "${base}_7r4"     "${base}_6walk50" --total-steps 2000000 --push-range 0 0 --slip-penalty 50 \
    --alternation-guard terminate --flight-tol 0 --slip-excess-penalty 50
stage r4b    "${base}_8r4b"    "${base}_7r4"     --total-steps 2000000 --push-range 0 0 --slip-penalty 50 \
    --alternation-guard terminate --flight-tol 0 --slip-excess-penalty 100
stage push   "${base}_9push"   "${base}_8r4b"    --total-steps 2000000 --alternation-guard terminate --flight-tol 0 \
    --slip-excess-penalty 100

echo "=== final eval $(date +%T)"
python -u scripts/eval_policy.py --run "$OUT/${base}_9push" --episodes "$EVAL_EPISODES" --fresh ${EVAL_FLAGS[@]+"${EVAL_FLAGS[@]}"} \
    --conditions nominal friction push --out "$OUT/${base}_9push/eval_full" | tail -n 60
echo "=== done $(date +%T)"
