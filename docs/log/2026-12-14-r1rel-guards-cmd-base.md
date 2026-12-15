---
date: 2026-12-14
stream: frame
branch: cmd_relabel
commit: uncommitted
status: done
artifacts: []
---
# r1rel wrench and penetration guards, commanded base on the nominal

**What changed:** `r1rel_guards` turns on the existing wrench-hold and TCP-penetration checks for r1rel. Defaults are 120 N and 35 mm, from `r1rel_max_force_n` and `r1rel_max_tcp_penetration_m`. Commanded mode composes on the previous chunk's nominal target. `ts_pose_cmd_live_0` is that nominal; `ts_pose_vt_live_0` is the virtual target.

**Why:** The r1rel runtime is built with no safety limits, so both checks were off. Composing on the virtual target adds the force offset again every horizon.

**Result / status:** `test_cmd_base.py`, `test_r1rel_guards.py`, and `test_r1rel_local.py` passed (16). Not run on the robot. The cap is still open to change before tomorrow's run.

**Repro:** `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest surface/tests/test_cmd_base.py surface/tests/test_r1rel_guards.py surface/tests/test_r1rel_local.py -q`
