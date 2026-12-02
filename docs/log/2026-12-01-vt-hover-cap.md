---
date: 2026-12-01
stream: frame
branch: r1rel_local
commit: uncommitted
status: done
artifacts:
  - /home/boeing/data/control_log/oct_v35_h4s_r1rel_local_e-1_rollout1_1796168206
  - /home/boeing/umi_ft_ws/analysis/drift_rca_2026-12-01/accum_lift.json
---
# Hover cap for an outside virtual target

**What changed:** `UMIFT_VT_MAX_HOVER_MM`, unset by default, pulls a virtual target that is outside the surface back to that clearance. Penetration clamp is unchanged.

**Why:** On accum rollout `1796168206` the TCP rose from 29 mm to 306 mm off the mesh. The accum shift was at most 5.4 mm and tangent (`t2 · n = 0`). Removing it leaves the same climb. The depth clamp does not move an outside target.

**Result / status:** Unit tests pass. Not run on the robot.

**Repro:** `pytest UMIFT_Data/tests/test_vt_hover.py`
