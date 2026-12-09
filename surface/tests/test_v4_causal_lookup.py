"""The smooth-checkpoint lookup is the 50 ms causal index."""

import numpy as np

from surface.backends.hardware.v4_field_runtime import causal_index_at


def test_causal_index_matches_the_smooth_frame_rule():
    times = np.arange(0.0, 0.30, 0.01)
    rgb = np.array([0.05, 0.12, 0.20])
    # At t=0.16 the cutoff is 0.11. Sample 0.11 is ready (next rgb 0.12
    # is already in). Sample 0.12 waits for rgb 0.20.
    index = causal_index_at(times, rgb, 0.16)
    assert times[index] == 0.11
    assert causal_index_at(times, rgb, 0.04) == -1
