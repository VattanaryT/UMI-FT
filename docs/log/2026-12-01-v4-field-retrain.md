---
date: 2026-12-01
stream: frame
branch: v4_field
commit: uncommitted
status: in-progress
artifacts:
  - /mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz
  - /mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.json
  - /mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/v4_follow_frames.npz
  - /mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/v4_action_pos_range.npz
---
# v4 field-frame retrain, not submitted

**What changed:** Built a fixture-frame field for the v4 demos with the October heat-gradient recipe. The dataset reads `stringer_v4_ffsA_reviewed` as stored and puts reference and virtual-target positions in the sealed follow frame. His training overrides are a new task yaml. The runner uses his ffsA controller, hist stiffness, and the field decode. Clamp stays off.

**Why:** The v4 tag-fixture demos sit on the October mold. The relative position frame is the only intended training change.

**Result / status:** Outward fraction 0.810 on the v4 free-space samples. Episode 0/1 near-surface normal jumps over 5 deg are 11.1% and 14.2%; tangent jumps are 0.81% and 0.77%. Follow replay on episodes 0 and 1 is 0 deg and 0 mm. Not submitted.

**Repro:** `fixb_build_mold_field.py` with scan `scan_20261008_170729/merged.ply`, `T_fixture_from_scanner_base.npy`, and `--source_zarr` the v4 ffsA zarr. `v4_build_follow.py`. `v4_replay_follow.py`. sbatch `v4_field_train_klone.sbatch` after the tar is on Hyak.
