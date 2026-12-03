"""v4_field_smooth runner for a checkpoint trained with no depth input.

Same field decode and hist-stiffness rebuild as v4_field_env_runner. Does not
start FFS. The committed controller already leaves set_depth_to_zero on, and
this entry point keeps ffsA off.
"""

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "UMIFT_Data/surface_frames_scripts"))

os.environ["UMIFT_V4_FIELD"] = "1"
os.environ["UMIFT_HIST_STIFFNESS"] = "1"
os.environ["UMIFT_FFSA_DEPTH"] = "0"
os.environ.setdefault(
    "UMIFT_V4_FIELD_NPZ",
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz",
)
os.environ.setdefault(
    "UMIFT_WORKCELL_EXTRINSICS",
    str(_ROOT / "PyriteConfig/tasks/umift/layup_workcell_extrinsics.yaml"),
)

from v4_field_runtime import install_postprocess

install_postprocess()

from PyriteEnvSuites.env_runners.umift_env_runner import main

if __name__ == "__main__":
    main()
