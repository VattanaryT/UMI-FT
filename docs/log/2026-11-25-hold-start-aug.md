---
date: 2026-11-25
stream: frame
branch: hold_start_aug
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/r4vt_field_v2n_v3r_liftos_sv4b/acp_replay_buffer.zarr
  - /mnt/data/umidata/ft/vtevy/rollouts/2026-11-24_liftos_hw_pe_guard
---
# Hold-start augmentation for sv4b-lift

**What changed:** New dataset `UmiFTDatasetSv4bLiftHoldAug` (p=0.15, default off). On a qualifying window the pose, RGB, and mold-geom history become the current step, and the whole left-wrench window is redrawn from the pe_guard h0 measurement (|F| mean 0.521 N). Labels are unchanged. The normalizer pass does not augment. New task yaml and sbatch; same zarr, mask, normalizer sha `250297835d33…`, exclusions, batch 64, gpu-l40s, top-k 2 plus latest. `UMIFT_HOST` is `/gscratch/scrubbed/vtevy/UMI-FT-hold_start_aug`.

**Why:** The 8 s start hold is still and about 0 N. Mid-episode training windows are not, so the policy hovers. `--demo-lookback` fixes pose on the robot; wrench and image stay live.

**Result / status:** Epoch slots: press 25123, stroke-start 2226, union 25123 (17839 windows). Augmented 3817 per epoch at seed 0. Stroke starts are the first 0.25 s of a press run of at least 0.2 s, so they sit inside the press set. Local smokes, batch 32, bf16, no checkpoint: 899 steps train_loss 0.239, then 100 steps train_loss 0.994. Not submitted.

**Repro:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest UMIFT_Data/tests/test_hold_start_aug.py -q` from this worktree with `surface_frames_scripts` on `PYTHONPATH`. Hyak archive and sbatch are in the chat that added this entry. Do not replace `UMI-FT-causal_foot`.
