# Report draft

Main source: ../report.tex. IEEEtran conference format, US letter, default 10 pt.
Teammates can read the current comparison status in ../README.md and ../roadmap.md.
Tables and plots use the December 10 metrics-v10 evaluation. No simulation,
training, or evaluator behavior was changed to prepare this report.

## Compile

From the repository root, run pdflatex report.tex twice. Alternatively upload
walking_hand_report_source.zip to Overleaf and select report.tex as the main
document. References are embedded; no BibTeX run is needed.
The accompanying PDF is compiled and visually checked at four US-letter pages.

Regenerate figures with:

    MPLCONFIGDIR=/tmp/walking-hand-mpl .venv/bin/python report_assets/build_figures.py

The generator uses runs/comparison and condition-matched seed-1000 recordings
in runs/compare_videos. The copied summary provides the exact plotted values.
Regenerating the simulator frames also requires those videos.

## Confirm before submitting

- Confirm author names/order and whether to use Nicole's formal name, Yu-Ting Shen.
- Confirm teaching staff accepts hand-ground locomotion as the manipulation problem.
  The draft explicitly states that no object is manipulated.
- Confirm which baseline components were covered in class. The report describes
  the actual IK and feedback without asserting unverified course coverage.
- Pure uses training seed 1; tactile uses training seed 0. These results are not
  a matched-training-seed ablation or a three-seed aggregate.
- Additional push training changes both training time and disturbance exposure.
- Keep falls, rule passes, and complete + rules distinct. At 0.8 N, push-trained
  tactile has one fall, one rule pass, and zero complete + rules trials.
- Twenty reset seeds do not establish training-seed robustness or guaranteed reliability.
- Deadline: December 11, 11:59 pm; follow the course's stated timezone.

## Video and submission

The 30-second recordings are source material, not the narrated final video.
Suggested 2 min 30 s sequence:

| Time | Content |
| --- | --- |
| 0:00-0:20 | Task, hand model, fingertip-only walking objective |
| 0:20-0:50 | Classical phase targets, IK equation, posture feedback |
| 0:50-1:20 | PPO stand residual, observations, tactile channels, curriculum |
| 1:20-1:50 | Nominal table and friction/push comparison |
| 1:50-2:15 | Strong-push palm-support clip; falls versus valid walking |
| 2:15-2:30 | Main result and training-seed/spatial limitations |

The report source ZIP is an editing/Overleaf package, not the complete-work ZIP.
The final archive must also contain code, configs, selected weights and matching
normalization files, evaluation data, demonstration videos, and the narrated video.
The runs directory is ignored by Git: include intended run artifacts explicitly.
