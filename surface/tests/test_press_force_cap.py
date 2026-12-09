"""Press-force cap: each step's VT depth stays at or under F_max / k."""

import numpy as np

from surface.backends.hardware.v4_field_runtime import cap_vt_depth_to_force

_T = np.eye(4)
_FOOT = np.zeros(3)
_NORMAL = np.array([0.0, 0.0, 1.0])


def _vt(depth_m):
    # Positive depth is into the mold, opposite the outward normal.
    return np.array([[0.0, 0.0, -depth_m, 1.0, 0.0, 0.0, 0.0]])


def test_limits_each_step_to_f_over_k():
    virtual = np.vstack([_vt(0.30), _vt(0.20)])
    capped, n_fired, raw = cap_vt_depth_to_force(
        virtual, _FOOT, _NORMAL, _T, [200.0, 400.0], 40.0
    )
    assert n_fired == 2
    assert raw == 80.0
    assert np.isclose(capped[0, 2], -0.20)  # 40 N / 200 N/m
    assert np.isclose(capped[1, 2], -0.10)  # 40 N / 400 N/m
    assert np.allclose(capped[:, 3:], virtual[:, 3:])


def test_leaves_a_shallower_target():
    virtual = _vt(0.10)
    capped, n_fired, raw = cap_vt_depth_to_force(
        virtual, _FOOT, _NORMAL, _T, [200.0], 40.0
    )
    assert n_fired == 0
    assert raw == 20.0
    assert np.allclose(capped, virtual)
