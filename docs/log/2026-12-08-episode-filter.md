---
date: 2026-12-08
stream: frame
branch: retrain_v2
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/vtevy/datasets/stringer_v4_fixb/episode_filter_v4.npz
  - /mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/long_dt_gt_100ms_v4.npz
---
# Episode filter for the v4 v2 mask

**What changed:** `filter_episodes.py` writes a long-dt-shaped mask from thresholds: dt > 100 ms, in-contact |d| > 100 mm, pose step > 50 mm, and whole-episode cuts for contact F·n < 0 on > 30% or a signed contact median outside ±8 mm. Training points at `episode_filter_v4.npz`. The normalizer was not refit. Launch and the pull path land under `/mnt/data/umidata/ft/vtevy/training_outputs/`.

**Why:** The 3 mm absolute-distance gate assumed the TCP origin was off the surface. The signed median is about 0. The mask should drop bad spans and episodes by rule.

**Result / status:** Local train yamls stay at `commit: uncommitted`. The archived copies under `/gscratch/scrubbed/vtevy/UMI-FT-retrain_v2/b3b4963ceaac08ed3b6b8d6450a3daa875fcf581` carry that hash. v4 flags 37110/694498 samples (5.34%). Whole episodes 7 (F·n negative 74%), 14 (median +13.5 mm), 30 (F·n negative 48%). In-contact |d| > 100 mm spans: episode 4 at 24.0–24.1 s (7 samples), 52 at 7.5–8.2 s and 10.5–11.4 s, 54 at 31.3–41.9 s in four strokes. Episode 53’s |d| > 100 mm is off contact (max contact |d| 83 mm), so the contact rule leaves it. No dt gaps and no 50 mm steps. v3.5 r1rel, record only: episodes 35 and 44 excluded, spans on 38 and 47, 3.55% of samples. Not a retrain.

**Repro:** `python UMIFT_Data/surface_frames_scripts/filter_episodes.py --zarr <v4 v2 zarr> --thresholds UMIFT_Data/surface_frames_scripts/configs/filter_episodes.yaml --out /mnt/data/umidata/ft/vtevy/datasets/stringer_v4_fixb/episode_filter_v4.npz`
