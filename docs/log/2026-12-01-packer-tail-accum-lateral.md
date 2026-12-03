---
date: 2026-12-01
stream: frame
branch: r1rel_local
commit: uncommitted
status: done
artifacts:
  - /home/boeing/umi_ft_ws/analysis/drift_rca_2026-12-01/profile_horizon_growth.json
  - /home/boeing/umi_ft_ws/analysis/drift_rca_2026-12-01/accum_replay.json
  - /home/boeing/umi_ft_ws/analysis/drift_rca_2026-12-01/demo_centerline.npz
---
# Incremental packer and accumulated t2 clamp

**What changed:** `UMIFT_PACKER_INCREMENTAL=1` rebuilds only the last 0.3 s of the follow integral. `UMIFT_VT_LATERAL_MODE=accum` with `UMIFT_VT_MAX_LATERAL_ACCUM_MM` shifts the nominal and the virtual target by the excess foot offset along t2. Per-step lateral stays off unless `UMIFT_VT_MAX_LATERAL_MM` is set. Depth clamp is unchanged.

**Why:** On rollout1_1796165845 the horizon gap grew from 0.67 s to 2.67 s because `follow_frames` reran on the whole 500 Hz buffer (0.14 s at 15 s, 2.29 s at 259 s). The mesh query stayed under 0.05 s and the policy forward stayed at 0.05 s.

**Result / status:** Incremental replay matches a full rebuild to <1e-5 deg and 0 mm on the ready prefix. Tail rebuild is 0.011 s early and 0.034 s at the end. Accum replay is open-loop (the logged foot does not move). Not yet run on the robot.

**Repro:** `UMIFT_PACKER_INCREMENTAL=1 UMIFT_VT_LATERAL_MODE=accum UMIFT_VT_MAX_LATERAL_ACCUM_MM=4` and `pytest UMIFT_Data/tests/test_vt_accum.py UMIFT_Data/tests/test_vt_clamp.py`.
