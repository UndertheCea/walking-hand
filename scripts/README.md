# Scripts

## Baseline and comparison

| Script | Purpose |
| --- | --- |
| `run_2d.py` | Watch or smoke-test a planar walk (`--strategy tip\|com\|cp\|wbc\|force`) |
| `eval_policy.py` | Fair evaluation with metrics v10, CSV output, and optional videos |
| `run_baseline_robustness.py` | Batch the 10 planar baselines at 20 episodes |
| `comparison_data.py` | Load the comparison catalog and reject incompatible results |
| `record_compare_videos.py` | Record catalog clips of up to 30 seconds and refresh the duration index |
| `compare_app.py` | Streamlit overview charts and condition-matched videos |

**Params in git:** `configs/baseline_defaults.json`, `configs/comparison_runs.json`  
**Local results, not in git:** `runs/comparison/`, `runs/compare_videos/`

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

- **1. Overview** shows method checkboxes and Nominal / Friction / Push charts.
- **2. Videos** plays every registered method for the selected condition and level.

The app reads `configs/comparison_runs.json` and `runs/comparison/`. It includes the ten classical profiles and four v3 PPO checkpoints. Copy those folders before opening the app on another computer.

Charts use 20 episodes of up to 60 seconds. Videos use one episode of up to 30 seconds. The default chart counts episodes that finish the 60-second horizon and pass R1–R6.

```bash
python scripts/record_compare_videos.py
# optional: --methods tip2d_cl pure_v3s_s1_9push
python scripts/record_compare_videos.py --index-only
```

### Fair baseline robustness (20 episodes)

```bash
python scripts/run_baseline_robustness.py
# optional: --controllers tip2d_cl com2d_cl   or   --dry-run
```

A new robustness run writes `runs/baseline_results/robustness/<controller>/`. The current app does not read that folder. Publish a verified result by placing it under `runs/comparison/evaluations/` and pointing `configs/comparison_runs.json` at that folder.

## RL / env

`train_ppo.py`, `train_residual_ppo.py`, `run_matrix.py`, `preflight.py`, `rl_common.py`, `check_env.py`, `check_docs.py`, `view.py`, `render.py`, `curriculum_v3.sh`
