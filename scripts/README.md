# Scripts

## Baseline (active)

| Script | Purpose |
| --- | --- |
| `run_2d.py` | Watch / smoke planar walk (`--strategy tip\|com\|cp\|wbc\|force`) |
| `eval_policy.py` | Fair eval (metrics v10), CSV + optional videos |
| `run_baseline_robustness.py` | Batch baseline nominal+friction+push at **20 eps** (fair vs PPO) |
| `record_compare_videos.py` | 1-ep videos per condition → `runs/compare_videos/` |
| `compare_app.py` | Streamlit: Overview charts + Videos sessions |

**Params (share with teammates via git):** `configs/baseline_defaults.json`  
**Controllers:** `walking_hand/baseline/` + `tuned_defaults.py`  
**Local results (not in git):** `runs/baseline_results/`, `runs/compare_videos/`

```bash
mjpython scripts/run_2d.py --strategy com --controller ol --render
python scripts/eval_policy.py --controller com2d_ol --env WalkingHand-v3 \
  --conditions nominal --episodes 5 --video 1
```

### Compare baselines vs RL

```bash
pip install -r requirements-viz.txt
streamlit run scripts/compare_app.py
```

- **1. Overview** — method checkboxes (left) + Nominal / Friction / Push charts  
- **2. Videos** — plays all methods at once for the selected condition/level (no silent fallback to nominal)

Condition-matched clips:

```bash
python scripts/record_compare_videos.py
# optional: --methods tip2d_cl walk_v1_push
```

### Fair baseline robustness (20 episodes)

```bash
python scripts/run_baseline_robustness.py
# optional: --controllers tip2d_cl com2d_cl   or   --dry-run
```

Writes `runs/baseline_results/robustness/<controller>/` (same grid as PPO evals: seed_base 1000, sagittal push).

`--video` on `eval_policy.py` records nominal (N clips) plus **one clip per friction and push value**.

## RL / env

`train_ppo.py`, `train_residual_ppo.py`, `run_matrix.py`, `preflight.py`, `rl_common.py`, `check_env.py`, `view.py`, `render.py`
