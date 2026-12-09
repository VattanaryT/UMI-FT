---
date: 2026-12-09
stream: frame
branch: surface_frame
commit: uncommitted
status: in-progress
artifacts: []
---
# Second prune list

**What changed:** Names for the later prune. Nothing here was deleted. `experiments/` and `closedloop_sim/` stay in the surface_frames worktree.

**Why:** These scripts still insert `experiments` on `sys.path` or write under `closedloop_sim`. Repointing them would keep the leftover trees alive.

**Result / status:** Prune these instead of repointing. The older r1/r2/r4 yamls and their sbatch files are already on this pass. So are the task configs whose normalizer or pose-jump paths still point at `UMI-FT-surface_frames/UMIFT_Data/surface_frames_scripts` (those files are already missing).

**Do not repoint:**

- `surface/backends/replay/replay_guard_train_frame.py` inserts `experiments`
- `surface/backends/replay/raw_pose_replay.py` inserts `experiments`
- `surface/backends/replay/drive_runner.py` inserts `experiments`
- `surface/labels/heading_tilt_layer.py` inserts `experiments/eval`
- `surface/eval/verify_mold_geom_fix.py` inserts `experiments/eval`
- `surface/eval/mold_geom_gap.py` inserts `experiments/eval`
- `surface/tests/test_r4vt_horizon.py` inserts `experiments/eval`
- `surface/sim/spring_plant/run_lift_deploy.py` writes `closedloop_sim/out_lift_deploy`
- `surface/sim/spring_plant/run_lift_ep9.py` writes `closedloop_sim/out_lift_ep9`
- `surface/sim/spring_plant/compare_r1rel_b.py` writes `closedloop_sim/out_r1rel_b` and reads `out_lift_deploy`
- `surface/sim/spring_plant/compare_v3r_r1rel_rgb.py` writes `closedloop_sim/out_v3r_r1rel_rgb`
- `surface/sim/spring_plant/compare_v3r_r1rel_intersect.py` writes `closedloop_sim/out_v3r_r1rel_intersect`

**Repro:** not yet run.
