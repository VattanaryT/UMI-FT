---
date: 2026-11-25
stream: data
branch: heldout_mold2
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020/openloop_scores.json
  - /mnt/data/umidata/ft/training_outputs/oct_v35_h4s_r4vt_field_v2n_v3r_liftos/latest.ckpt
  - /mnt/data/umidata/ft/training_outputs/oct_v35_h4s_odom_r1rel_valtopk/checkpoints/epoch=0025-val_loss=0.032.ckpt
---
# Blue held-out open loop, episodes 1-5

**What changed:** `heldout_blue_openloop.py` scores liftos and r1rel on blue episodes 1-5. New npz files only. Episode 3 liftos reuses `openloop_ep3.npz`.

**Why:** Same approximate field (no fixture tag, ~9 mm registration). δn < 0 is press, the episode 9 open-loop step.

**Result / status:** Contact force error median 8.7-13.0 N (p90 18.8-33.5). Hover on contact steps 0.53-0.90. Lift recall 0.55-0.95. Liftos travel is short of the demo; r1rel is closer. Table in `openloop_scores.json`.

**Repro:** `python UMIFT_Data/surface_frames_scripts/heldout_blue_openloop.py`
