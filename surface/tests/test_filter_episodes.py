"""Synthetic checks for the episode filter. No zarr."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "surface"
sys.path.insert(0, str(SCRIPTS))

from surface.labels.filter_episodes import episode_reject, flag_dt, flag_far, flag_jump  # noqa: E402


def test_rules():
    assert list(flag_dt(np.array([0.0, 0.005, 0.2]), 0.1)) == [False, False, True]
    pos = np.zeros((3, 3))
    pos[2, 0] = 0.08
    assert list(flag_jump(pos, 0.05)) == [False, False, True]
    assert list(flag_far(np.array([0.0, 0.2, 0.2]), np.array([10.0, 10.0, 1.0]), 5.0, 0.1)) == [
        False,
        True,
        False,
    ]
    neg, med_bad, _med, frac = episode_reject(
        np.zeros(3),
        np.array([10.0, 10.0, 1.0]),
        np.array([-1.0, -1.0, 5.0]),
        5.0,
        0.30,
        8.0,
    )
    assert neg and not med_bad and frac == 1.0
    neg, med_bad, med, _frac = episode_reject(
        np.array([0.001, 0.001]),
        np.array([10.0, 10.0]),
        np.array([1.0, 1.0]),
        5.0,
        0.30,
        8.0,
    )
    assert not neg and not med_bad and abs(med - 0.001) < 1e-12
