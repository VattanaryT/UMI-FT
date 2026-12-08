---
date: 2026-12-08
stream: frame
branch: retrain_v2
commit: uncommitted
status: done
artifacts:
  - UMIFT_Data/surface_frames_scripts/configs/molds/training_stringer_v4.yaml
  - UMIFT_Data/surface_frames_scripts/configs/launch/r1rel_local_v2.yaml
---
# v4 field is the training mold

**What changed:** `training_stringer_v4.yaml` points at the v4 field, its smooth sidecar, the October extrinsics, and `fixb_mold_fixture.ply`. `configs/launch/r1rel_local_v2.yaml` uses that mold. `training_stringer.yaml` is marked superseded in `datasets/registry.yaml` and was not edited.

**Why:** The v4 and October meshes are the same surface in the October fixture frame. The 388 mm vertex gap is order, not shape.

**Result / status:** Symmetric surface distance is 0.000 mm. Not committed. Robot not run.

**Repro:** `python UMIFT_Data/surface_frames_scripts/launch.py configs/launch/r1rel_local_v2.yaml --resolve`
