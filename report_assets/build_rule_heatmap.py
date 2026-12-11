"""Nominal per-rule pass counts (metrics v10) for all 14 compared methods.

Reads runs/comparison/evaluations/<method>/episodes.csv and writes
report_assets/figures/rule_heatmap.{pdf,png}. Read-only use of the frozen
v10 evaluation; nothing is re-simulated.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'runs/comparison/evaluations'
OUT = ROOT / 'report_assets/figures'
OUT.mkdir(exist_ok=True)

METHODS = [
    ('tip2d_ol', 'TIP OL'), ('tip2d_cl', 'TIP CL'),
    ('com2d_ol', 'COM OL'), ('com2d_cl', 'COM CL'),
    ('cp2d_ol', 'CP OL'), ('cp2d_cl', 'CP CL'),
    ('wbc2d_ol', 'WBC OL'), ('wbc2d_cl', 'WBC CL'),
    ('force2d_ol', 'FORCE OL'), ('force2d_cl', 'FORCE CL'),
    ('pure_v3s_s1_8r4b', 'Pure pre'), ('pure_v3s_s1_9push', 'Pure push'),
    ('tact_v3s_s0_8r4b', 'Tactile pre'), ('tact_v3s_s0_9push', 'Tactile push'),
]
COLS = [f'r{i}_ok' for i in range(1, 7)] + ['walk_rules_ok']
COL_LABELS = ['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'All']


def as_bool(s):
    return s.astype(str).str.strip().str.lower() == 'true'


rows = []
for mid, _ in METHODS:
    df = pd.read_csv(EVAL / mid / 'episodes.csv')
    nom = df[df.condition == 'nominal']
    assert len(nom) == 20, (mid, len(nom))
    rows.append([int(as_bool(nom[c]).sum()) for c in COLS])
counts = pd.DataFrame(rows, index=[m for m, _ in METHODS], columns=COL_LABELS)
counts.to_csv(OUT.parent / 'rule_pass_nominal.csv')

plt.rcParams.update({'font.size': 7, 'pdf.fonttype': 42})
cmap = LinearSegmentedColormap.from_list('pass', ['#f4f6f8', '#1378a5', '#0b3f57'])
fig, ax = plt.subplots(figsize=(3.4, 2.2), layout='constrained')
ax.imshow(counts.values, cmap=cmap, vmin=0, vmax=20, aspect='auto')
for i in range(counts.shape[0]):
    for j in range(counts.shape[1]):
        v = counts.iat[i, j]
        ax.text(j, i, str(v), ha='center', va='center', fontsize=6,
                color='white' if v >= 11 else '#222222')
ax.set_xticks(range(len(COL_LABELS)), COL_LABELS)
ax.set_yticks(range(len(METHODS)), [l for _, l in METHODS])
ax.xaxis.tick_top()
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
# Separate classical from PPO, and the per-rule columns from the conjunction.
ax.axhline(9.5, color='black', lw=0.8)
ax.axvline(5.5, color='white', lw=2.0)
ax.set_xticks([x + 0.5 for x in range(len(COL_LABELS) - 1)], minor=True)
ax.set_yticks([y + 0.5 for y in range(len(METHODS) - 1)], minor=True)
ax.grid(which='minor', color='white', lw=0.6)
ax.tick_params(which='minor', length=0)
fig.savefig(OUT / 'rule_heatmap.pdf')
fig.savefig(OUT / 'rule_heatmap.png', dpi=250)
print(counts)
