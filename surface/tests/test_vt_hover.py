"""Outside virtual targets stay put unless UMIFT_VT_MAX_HOVER_MM is set."""

import os
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "surface"
sys.path.insert(0, str(SCRIPTS))

from surface.backends.hardware.mold_aware_runtime import clamp_vt_positions  # noqa: E402


def test_hover_cap_pulls_an_outside_target_in():
    nominal = np.array([[0.0, 0.0, 0.30]])
    vt = np.array([[0.0, 0.0, 0.30]])
    foot = np.array([[0.0, 0.0, 0.0]])
    normal = np.array([[0.0, 0.0, 1.0]])
    out, report = clamp_vt_positions(nominal, vt, foot, normal, 0.010, 1.0, max_hover_m=0.010)
    np.testing.assert_allclose(out, [[0.0, 0.0, 0.010]], atol=1e-9)
    assert report["vt_clamp_fired"][0] == 1
    np.testing.assert_allclose(report["vt_depth_clamped_m"], [-0.010])


def test_unset_hover_leaves_an_outside_target():
    os.environ.pop("UMIFT_VT_MAX_HOVER_MM", None)
    nominal = np.array([[0.0, 0.0, 0.0]])
    vt = np.array([[0.0, 0.0, 0.30]])
    foot = np.array([[0.0, 0.0, 0.0]])
    normal = np.array([[0.0, 0.0, 1.0]])
    out, report = clamp_vt_positions(nominal, vt, foot, normal, 0.010, 0.010)
    np.testing.assert_allclose(out[:, 2], [0.30])
    assert report["vt_clamp_fired"][0] == 0
