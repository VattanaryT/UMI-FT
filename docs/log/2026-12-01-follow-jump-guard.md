---
date: 2026-12-01
stream: bc
branch: r1rel_local
commit: uncommitted
status: done
artifacts:
  - /home/boeing/umi_ft_ws/analysis/drift_rca_2026-12-01/follow_guard_replay.json
  - /home/boeing/umi_ft_ws/analysis/drift_rca_2026-12-01/layup_workcell_extrinsics_contact_fit.yaml
---
# Follow-frame jump guard

**What changed:** `UMIFT_FOLLOW_JUMP_GUARD=1` holds the previous committed follow frame when the new one rotates more than `UMIFT_FOLLOW_MAX_STEP_DEG` (default 10) or the foot hops more than 15 mm. The horizon log gains `follow_jump_rejected` and `follow_jump_deg`. Off leaves the lookup unchanged.

**Why:** The field rollout's mold frame stepped 10.4 deg at 4.0 s and 48.9 deg at 17.5 s. The guard is the runtime check for that class of step.

**Result / status:** Offline replay of rollout1_1796158592 rejects from horizon 6 (t=4.0 s, 10.4 deg) through the end, because a held frame stays held while the candidate keeps moving. Guarded t2 walk -116.6 mm, unguarded -132.4 mm. Not yet run on the robot.

**Repro:** `UMIFT_FOLLOW_JUMP_GUARD=1 UMIFT_FOLLOW_MAX_STEP_DEG=10` with the field checkpoint and the October extrinsics. Replay script: `analysis/drift_rca_2026-12-01/replay_follow_guard.py`.
