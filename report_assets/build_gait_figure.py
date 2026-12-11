"""Gait and failure-mode figure built from the existing seed-1000 compare videos.

Nothing is re-simulated. Frames are cut with ffmpeg from runs/compare_videos/ and
saved in report_assets/gait_frames/; the composite goes to
report_assets/figures/gait_failures.{pdf,png}.

Top row: push-trained pure PPO, one stride from the 0.6 N clip *before its first
push* (first push at control step 236 = 4.72 s, from pushes.csv). The nominal clip
for this checkpoint is not in the shared dataset. Stance/swing labels are read
from the video (index tip is the far, forward tip; middle tip the near, rear one
for the side camera at azimuth 90).
Bottom row: failure modes from the same video set.
"""
from pathlib import Path
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / 'runs/compare_videos'
FRAMES = ROOT / 'report_assets/gait_frames'
OUT = ROOT / 'report_assets/figures'
FRAMES.mkdir(exist_ok=True)

STRIDE_CLIP = VID / 'pure_v3s_s1_9push/videos/push_0.6_seed1000.mp4'
STRIDE = [  # (time s, label)
    (2.24, 'both tips down'),
    (2.32, 'middle swing'),
    (2.40, 'index lift-off'),
    (2.46, 'index swing'),
    (2.54, 'both tips down'),
    (2.62, 'middle swing'),
]
STRIDE_CROP = 'crop=240:120:230:300'          # fingertip region of the 640x480 frame
PANEL_CROP = 'crop=560:330:40:90'             # hand region
FAILURES = [  # (clip, time s or None for last frame, title)
    (VID / 'tact_v3s_s0_9push/videos/push_0.8_seed1000.mp4', 12.0,
     '(b) Tactile PPO, 0.8 N pushes: palm support, no fall'),
    (VID / 'pure_v3s_s1_9push/videos/push_0.8_seed1000.mp4', None,
     '(c) Pure PPO, 0.8 N pushes: fall at 8.6 s'),
    (VID / 'tip2d_cl/videos/nominal_seed1000.mp4', 20.0,
     '(d) TIP CL, nominal: no fall, fails R1, R2, R4–R6'),
]


def grab(clip, t, crop, out):
    seek = ['-sseof', '-0.1'] if t is None else ['-ss', f'{t:.3f}']
    subprocess.run(['ffmpeg', '-loglevel', 'error', *seek, '-i', str(clip),
                    '-frames:v', '1', '-vf', crop, '-y', str(out)], check=True)
    return plt.imread(out)


for p in [STRIDE_CLIP] + [f[0] for f in FAILURES]:
    assert p.exists(), p

plt.rcParams.update({'font.size': 7, 'pdf.fonttype': 42})
fig = plt.figure(figsize=(6.9, 2.75), layout='constrained')
top, bottom = fig.subfigures(2, 1, height_ratios=[0.78, 1.45])
top.suptitle('(a) Pure PPO (push-trained): one stride '
             '(frames from the 0.6 N clip before its first push at 4.72 s)', fontsize=7)
axs = top.subplots(1, len(STRIDE))
for ax, (t, label) in zip(axs, STRIDE):
    img = grab(STRIDE_CLIP, t, STRIDE_CROP, FRAMES / f'pure_push_stride_{t:.2f}s.png')
    ax.imshow(img)
    ax.set_title(f'{t:.2f} s', fontsize=6.5, pad=1.5)
    ax.set_xlabel(label, fontsize=6.5, labelpad=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)

axs = bottom.subplots(1, len(FAILURES))
names = ['tact_push_0.8N_12s', 'pure_push_0.8N_last', 'tip_cl_nominal_20s']
for ax, (clip, t, title), name in zip(axs, FAILURES, names):
    img = grab(clip, t, PANEL_CROP, FRAMES / f'{name}.png')
    ax.imshow(img)
    ax.set_title(title, fontsize=6.5, pad=2)
    ax.axis('off')

fig.savefig(OUT / 'gait_failures.pdf')
fig.savefig(OUT / 'gait_failures.png', dpi=250)
print('wrote', OUT / 'gait_failures.pdf')
