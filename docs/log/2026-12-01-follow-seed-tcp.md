---
date: 2026-12-01
stream: bc
branch: r1rel_local_best
commit: uncommitted
status: done
artifacts: []
---
# Not-ready follow lookup can use the TCP seed

**What changed:** `UMIFT_FOLLOW_SEED_TCP=1` (default off) makes a not-ready packer return the TCP-seeded `follow_frames` sample instead of the raw field frame. Only this worktree.

**Why:** At horizon 0, `ready=0` returned the field frame, 177° from the TCP seed training uses as `mold_R_follow_0[0]`. Virtual-target decode missed the training-index follow by 538 mm (5845) and 484 mm (9152).

**Result / status:** With the flag, both horizon-0 decodes match that follow to 0.000 mm. The 180°/s slew is the same `follow_frames` call training uses; this flag does not change it. Not yet run on the robot.

**Repro:** `UMIFT_FOLLOW_SEED_TCP=1` on `UMI-FT-r1rel_local_best`, with depth 100, lateral 1, exec 6, HIST.
