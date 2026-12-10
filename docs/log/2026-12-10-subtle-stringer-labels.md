---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/vtevy/datasets/subtle_stringer_fixb/r1rel_local_v2_anchor/acp_replay_buffer.zarr
  - /mnt/data/umidata/ft/vtevy/datasets/subtle_stringer_fixb/shared/long_dt_subtle.npz
  - /mnt/data/umidata/ft/vtevy/datasets/subtle_stringer_fixb/shared/exclusion_stats.json
---
# Subtle stringer mold-frame labels

**What changed:** Labeled `blue_stringer_evals` (episodes 0–5) with the existing blue field into a new zarr. The source zarr was not modified. Filter mask and exclusion report are new files. Registry row `subtle_stringer_fixb`.

**Why:** Open-loop and a later fine-tune need mold-frame labels. The field already existed, so none was built.

**Result / status:** 6 episodes, 76024 steps, stiffness unchanged. Standard filter: no episode excluded, 0 flagged samples. Contact signed-distance medians are -4.8 to +4.6 mm. Speed stays under 1 m/s. Twelve normal flips and a few wrench samples above 80 N are recorded and not masked. ICP identity RMS 11.3 mm is the label-noise caveat. The normalizer row points at the v4 base pickle.

**Repro:** `python surface/datasets/r1rel_local_v2_build_zarr.py --source /mnt/data/umidata/ft/datasets/blue_stringer_evals/acp_replay_buffer.zarr --dest /mnt/data/umidata/ft/vtevy/datasets/subtle_stringer_fixb/r1rel_local_v2_anchor/acp_replay_buffer.zarr --field /mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020/fixb_field.npz` then `python surface/labels/filter_episodes.py --zarr <dest> --thresholds surface/configs/filter_episodes.yaml --out /mnt/data/umidata/ft/vtevy/datasets/subtle_stringer_fixb/shared/long_dt_subtle.npz`.
