---
date: 2026-12-07
stream: frame
branch: viewer_lock
commit: uncommitted
status: done
artifacts: []
---
# Lock viewer layouts

**What changed:** Added `viewers/layout_spec.yaml`, `viewers/layout_lock.py`, `UMIFT_Data/tests/test_viewer_layout_lock.py`, and a repo-root `AGENTS.md`. No existing viewer, config, zarr, label, normalizer, sidecar, extrinsics yaml, or golden npz was edited. Worktree `UMI-FT-viewer_lock` is `viewer_lock` at `fe46a4f` (from `surface_frame`). Worktree email is `vtevy@uw.edu`.

**Why:** Viewer layout and format should stay put unless Vat approves a change. New data traces in an existing panel should not need a layout edit.

**Result / status:** Layout snapshot: 5 passed. Full suite, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, pyrite, this worktree: 346 passed, 6 failed, 9 collection errors, 1 skipped. One-process runs of the whole suite and of `UMIFT_Data/tests` were OOM-killed (SIGKILL, ~28 GB). Counts are from PyriteML, PyriteUtility, and PyriteEnvSuites as directories, and each `UMIFT_Data/tests/test_*.py` in its own process (`test_score_sign_flip.py` retried alone after the directory kill). Failures are on files this change does not edit. Waiting on Vat before any layout change or commit.

`view_smooth_frame.py` still fails at import once `surface_frames_scripts` is on the path. Its anchor expects view_oct's r1rel series to end at `dR deg` then `];`. view_oct now has `.concat(labelStages(d, "x"))` there, so `_page()` raises `RuntimeError` and the snapshot records `blocked: true`. The test does not rebuild or patch that page. `test_tcp_velocity_labels.py` dies earlier in the suite: `ModuleNotFoundError: view_oct` (that file does not add the scripts directory).

Suite failures (pre-existing):
- `test_e40_rollout_prep.py`: 3 failed (`mold_aware_runtime`, `fixb_smooth_field` not on the path). 1 passed.
- `test_golden.py`: `10ad6ae:batch_umift_oct_fixb_r4vt_h4s missing on this checkout`.
- `test_r4_runtime_fix.py`: 2 failed (runner source no longer contains the expected `r4vt` strings). 7 passed.
- Collection: `test_hist_stiffness.py` (`mold_aware_runtime`); `test_hold_start_aug.py` (`hold_start_aug`); `test_pad_episode_start.py` and `test_umift_image_prep.py` (`umift`); `test_pose_jump_mask.py` (`fixb_pose_jump`); `test_r4_10_action.py` (`fixb_dataset`); `test_tcp_glitch.py` (`fixb_labels`); `test_tcp_velocity_labels.py` (`view_oct`); `test_v4_causal_lookup.py` (`v4_field_runtime`).

Passed by directory: PyriteML 53, PyriteUtility 8, PyriteEnvSuites 75, UMIFT_Data 210. Paper regression skipped 1.

**Repro:**

```bash
cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-viewer_lock
source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-viewer_lock
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate pyrite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest UMIFT_Data/tests/test_viewer_layout_lock.py -q
```
