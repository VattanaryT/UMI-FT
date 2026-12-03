---
date: 2026-11-25
stream: data
branch: heldout_mold2
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020/hover_ep3.json
  - /mnt/data/umidata/ft/mold_aware_datasets/stringer_v3.5_fixb_odom_corr/r4vt_field_v2n_v3r_liftos/acp_replay_buffer.zarr
---
# Blue episode 3 hover is the ensembled fixture position

**What changed:** `heldout_blue_hover.py` checks the δn sign, the mold-geom range, a one-at-a-time swap against episode 9, and the PCA long-axis sign.

**Why:** Saved chained δn is +9 mm on contact while |F·n| is about 10 N.

**Result / status:** δn < 0 is press, the same column force_openloop treats as a lift when positive. The newest action step is a press (about -6 mm). The +9 mm is the temporal blend: later steps in the chunk vote positive. Replacing eef_pos with the matched episode 9 mold-PCA sample drops that blend from +17 mm to -3 mm. Mold geom, RGB, and wrench leave it positive. Blue mold-PCA positions and signed distance are inside the training range. The open loop feeds fixture xyz, and 47% of those values sit outside the training mold-PCA range. PCA axes agree within 8°; t1 follows +x on both molds.

**Repro:** `python UMIFT_Data/surface_frames_scripts/heldout_blue_hover.py`
