---
date: 2026-12-08
stream: frame
branch: viewer_ports
commit: uncommitted
status: done
artifacts: []
---
# Pytest path and viewer port registry

**What changed:** Added repo-root `pytest.ini` (`pythonpath` for `UMIFT_Data/surface_frames_scripts` and `UMIFT_Data`, `testpaths` for the four test dirs), `viewers/ports.yaml`, and `UMIFT_Data/tests/test_viewer_ports.py`. No listen call, viewer, `view_smooth_frame.py`, or `test_tcp_velocity_labels.py` was edited. Pytest in `pyrite` is 9.1.1, so no `conftest.py` path edit.

**Why:** Tests that import surface-frame modules or the `umift` package were failing because those directories are not on `PYTHONPATH`. Several viewers still share a default port; the registry records that until the listen calls change.

**Known port conflicts:** 8810 `view_rollout`, `rollout_view`, `robot_viz`. 8811 `view_rollout`, `scene_view`. 8812 `view_rollout`, `serve_8812_lift_deploy`, `scene_view_abc`. 8081 `mold_calib_viser`, `mold_calib_manual_view`. A new shared port fails the test. File moves stay on hold until `retrain_v2` has merged into `surface_frame`.

**Result / status:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, one process per file. Port registry 1 passed. Layout lock 5 passed. Path files now pass: `test_e40_rollout_prep.py` 4, `test_hold_start_aug.py` 8, `test_pose_jump_mask.py` 3, `test_r4_10_action.py` 6, `test_tcp_glitch.py` 5, `test_v4_causal_lookup.py` 1, `test_hist_stiffness.py` 5, `test_pad_episode_start.py` 8, `test_umift_image_prep.py` 5. `test_r4_runtime_fix.py` 9 passed on this checkout. Still failing: `test_tcp_velocity_labels.py` collection `RuntimeError` (stale `view_smooth_frame` anchor, not patched). `test_golden.py` still fails: `10ad6ae:batch_umift_oct_fixb_r4vt_h4s missing on this checkout`. Waiting on approval before commit.

**Repro:**

```bash
cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-viewer_ports
source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-viewer_ports
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate pyrite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest UMIFT_Data/tests/test_viewer_ports.py -q
```
