---
date: 2026-12-01
stream: frame
branch: r1rel_local
commit: uncommitted
status: done
artifacts:
  - /home/boeing/data/control_log/r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout0_1796157582
---
# VT clamp keeps the hist stiffness recipe

**What changed:** A fired `UMIFT_VT_CLAMP` step rebuilds the 6×6 with `rebuild_hist_stiffness` when `UMIFT_HIST_STIFFNESS=1` (3000 N/m, rotation 100/20/20, commanded-target tool frame). With the flag off the rebuild stays 5000 N/m and 100 Nm/rad.

**Why:** The clamp rebuild was replacing the hist matrix on every fired step.

**Result / status:** Offline on rollout 1796157582 with depth 10 mm and lateral 4 mm: clamped spring peak 31.2 N. Not yet run with both flags on the robot.

**Repro:** `pytest UMIFT_Data/tests/test_vt_clamp.py PyriteEnvSuites/tests/test_hist_stiffness.py`
