"""v4 field-frame runner. His controller, clamp off, follow-frame decode on.

A v4_field_smooth checkpoint uses the causal follow lookup (50 ms lag, next
RGB already in the buffer). The sealed v4_field checkpoint keeps the ready-prefix
lookup. Does not start the robot by itself; ``main`` does.
"""

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_ROOT / "surface"))

os.environ["UMIFT_V4_FIELD"] = "1"
os.environ["UMIFT_HIST_STIFFNESS"] = "1"
os.environ.setdefault(
    "UMIFT_V4_FIELD_NPZ",
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz",
)
os.environ.setdefault(
    "UMIFT_WORKCELL_EXTRINSICS",
    str(_ROOT / "surface/configs/extrinsics/layup_workcell_extrinsics_20261116_orange.yaml"),
)

from surface.backends.hardware.v4_field_runtime import install_postprocess

install_postprocess()

from PyriteEnvSuites.env_runners.umift_env_runner import main

if __name__ == "__main__":
    main()
