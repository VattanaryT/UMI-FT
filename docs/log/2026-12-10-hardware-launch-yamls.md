---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: in-progress
artifacts: []
---
# Tomorrow's launch yamls

**What changed:** New launch yamls for v1 and v2 on the bell stringer and the subtle stringer. `r1rel_local_v2.yaml` is unchanged. Start poses are null until taught.

**Why:** The existing v2 launch points at a checkpoint path that is not on disk. v1 stays on the v3.5 field. v2 stays on the v4 field. Subtle launches use the blue field and blue_eye extrinsics.

**Result / status:** Not run on the robot. Waiting for review before commit.

**Repro:** `python surface/backends/hardware/launch.py configs/launch/r1rel_local_v2_noaug_bell.yaml --resolve`
