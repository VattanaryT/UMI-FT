"""The volume builder must not touch an existing field file."""

import pytest

from surface.field.freespace_build import build_volume


def test_refuses_existing_and_protected_directories(tmp_path):
    existing = tmp_path / "already.npz"
    existing.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        build_volume("mesh.npz", existing)
    with pytest.raises(ValueError):
        build_volume(
            "mesh.npz",
            "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/bell_new.npz",
        )
    with pytest.raises(ValueError):
        build_volume(
            "mesh.npz",
            "/mnt/data/umidata/ft/vtevy/sim/fields/wave_new.npz",
        )
