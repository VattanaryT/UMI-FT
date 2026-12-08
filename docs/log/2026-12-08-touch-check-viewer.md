---
date: 2026-12-08
stream: frame
branch: surface_frame
commit: uncommitted
status: done
artifacts: []
---
# Touch check on the calibration viewer

**What changed:** `touch_check.py` draws the v4 mesh, six hover frames, and the descent lines in the right-arm base frame on port 8083. `--arm` streams the TCP read-only. `--run` marks each contact with its normal error. Neither was run against the robot.

**Why:** pyrite has no viser, trimesh, or ur_rtde. The runner's arm path is `manip_server_pybind`, which starts the control server. The viewer stays in the geodude venv and RTDE stays in a keyence helper.

**Result / status:** `--dry-run` opened http://127.0.0.1:8083 and printed `No RTDE connection`. Not a robot run.

**Repro:** `python UMIFT_Data/surface_frames_scripts/touch_check.py --dry-run --arm` from the geodude venv, with `PYTHONPATH` including this worktree, `surface_frames_scripts`, and `PyriteConfig`.
