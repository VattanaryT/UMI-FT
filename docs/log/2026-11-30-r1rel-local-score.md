---
date: 2026-11-30
stream: frame
branch: r1rel_local
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/training_outputs/oct_v35_h4s_odom_r1rel_valtopk/checkpoints/epoch=0025-val_loss=0.032.ckpt
  - /home/boeing/umi_ft_ws/worktrees/UMI-FT-r1rel_local/UMIFT_Data/surface_frames_scripts/eval/r1rel_local_score/score.json
---
# r1rel open-loop score before r1rel_local

**What changed:** `eval/r1rel_local_score/score_r1rel_pair.py` scores r1rel with `action21_postprocess` and leaves an r1rel_local column for `to_global`. Viewers for the placed thin and blue molds are on 8820 and 8821.

**Why:** The r1rel_local job 43654282 is still training. The table should be ready before its epoch-25 checkpoint is pulled.

**Result / status:** Val episodes 9, 12, 28, 37, 41, 55 queries. Mean of per-episode means, r1rel: step 1/6/16/64 position 9.1/29.6/43.8/80.4 mm, rotation 2.5/6.3/11.8/20.6 deg. Stiffness mean is outlier-heavy (step 1 mean 238, median 27). Thin as_published has no stiffness and the TCP sits 67 mm off the placed mesh. Blue episodes 1–5, step 64 103 mm / 25 deg. Ep9 robot index 1219 (requested 1220): demo TCP stays outside the mesh; the virtual target is a press at steps 6 and 16 (−12 mm, −157 mm). r1rel_local column is empty. Long-stringer scan has no placed field.

**Repro:** `python UMIFT_Data/surface_frames_scripts/eval/r1rel_local_score/score_r1rel_pair.py`
