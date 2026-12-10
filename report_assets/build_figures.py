"""Regenerate paper figures from the frozen v10 comparison data."""
from pathlib import Path
import json
import hashlib
import shutil
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import imageio.v2 as imageio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report_assets/figures'
OUT.mkdir(exist_ok=True)
source = ROOT / 'runs/comparison/comparison_summary.csv'
if not source.exists():
    source = ROOT / 'report_assets/comparison_summary.csv'
df = pd.read_csv(source)
assert len(df) == 210 and (df.episodes == 20).all()
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})
methods = ['tip2d_cl', 'pure_v3s_s1_9push', 'tact_v3s_s0_9push']
labels = ['TIP CL', 'Pure PPO (push)', 'Tactile PPO (push)']
colors = ['#707782', '#1378a5', '#d88720']

fig, axs = plt.subplots(2, 2, figsize=(6.9, 3.5), layout='constrained')
for col, condition in enumerate(['friction', 'push']):
    for method, label, color in zip(methods, labels, colors):
        s = df[(df.method_id == method) & (df.condition == condition)].sort_values('value')
        axs[0,col].plot(s.value, s.distance_m_mean * 100, 'o-', ms=3, label=label, color=color)
        axs[1,col].plot(s.value, s.finished_rules_rate_mean * 100, 'o-', ms=3, color=color)
    axs[0,col].set_title('(a) Friction sweep' if col == 0 else '(b) Sagittal push sweep')
    axs[1,col].set_xlabel('Friction coefficient' if col == 0 else 'Push magnitude (N)')
    axs[1,col].set_ylim(-4,104)
    for row in range(2): axs[row,col].grid(alpha=.2)
axs[0,0].set_ylabel('Displacement (cm)')
axs[1,0].set_ylabel('Complete + rules (%)')
fig.legend(*axs[0,0].get_legend_handles_labels(), loc='outside upper center', ncol=3, frameon=False)
fig.savefig(OUT/'robustness.pdf')
fig.savefig(OUT/'robustness.png', dpi=200)
plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(6.9, 1.9), layout='constrained')
cases = [('pure_v3s_s1_9push','nominal', 12, '(a) Pure PPO: nominal'),
         ('tact_v3s_s0_9push','push_0.8', 20, '(b) Tactile PPO: 0.8 N'),
         ('tip2d_cl','nominal', 20, '(c) TIP CL: nominal')]
for ax,(method,cond,time,title) in zip(axs,cases):
    p=ROOT/f'runs/compare_videos/{method}/videos/{cond}_seed1000.mp4'
    if not p.exists():
        plt.close(fig)
        break
    reader=imageio.get_reader(p)
    fps=reader.get_meta_data()['fps']
    frame=reader.get_data(min(int(time*fps), reader.count_frames()-1))
    reader.close()
    ax.imshow(frame);ax.set_title(title);ax.axis('off')
else:
    fig.savefig(OUT/'simulation.pdf', bbox_inches='tight')
    fig.savefig(OUT/'simulation.png', dpi=200, bbox_inches='tight')
plt.close(fig)

# Include the exact plotted summary so the report source remains self-contained.
if source != ROOT/'report_assets/comparison_summary.csv':
    shutil.copy2(source, ROOT/'report_assets/comparison_summary.csv')
provenance={'metrics_version':10,'episodes_per_condition':20,'seed_base':1000,
            'horizon_steps':3000,'control_dt_s':.02,'summary_rows':len(df),
            'source':'runs/comparison/comparison_summary.csv',
            'video_seed':1000,'video_horizon_steps':1500}
provenance['summary_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
previous_path = ROOT/'report_assets/data_provenance.json'
if previous_path.exists():
    previous = json.loads(previous_path.read_text())
    for key in ('evaluation_commit', 'training_commit'):
        if key in previous:
            provenance[key] = previous[key]
(ROOT/'report_assets/data_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
print('Generated report figures and copied the exact source summary.')
