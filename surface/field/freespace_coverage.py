"""How far a stored field is actually relaxed, versus how far the TCP approaches.

``DiffusedOrientationField.rotations`` clamps outside the grid, so a finite
quaternion is not evidence that the cell was diffused. A sample is inside the
relaxed band only when ``abs(sd) < min(pad, band)``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Sim caches call build_field without pad or band, and the npz does not store them.
SIM_PAD_M = 0.04
SIM_BAND_M = 0.05
APPROACH_CUT_M = 0.005
OUT = Path("/mnt/data/umidata/ft/vtevy/freespace_field/coverage.json")

BELL_FIELD = Path("/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz")
BELL_ZARR = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/r1rel_local_v2_anchor/acp_replay_buffer.zarr"
)
SUBTLE_FIELD = Path("/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020/fixb_field.npz")
SUBTLE_ZARR = Path(
    "/mnt/data/umidata/ft/vtevy/datasets/subtle_stringer_fixb/r1rel_local_v2_anchor/acp_replay_buffer.zarr"
)
SIM_ZARR = Path("/mnt/data/umidata/ft/vtevy/sim/wipe_wave_v1.zarr.zip")
SIM_DIR = Path("/mnt/data/umidata/ft/vtevy/sim/fields")
SIM_NAMES = ("wave_mold", "wave", "convex", "concave", "bumps", "saddle", "flat")
VOLUME_FIELDS = (
    (
        "bell_v4_volume",
        Path("/mnt/data/umidata/ft/vtevy/freespace_field/bell_v4_cell0.0040_pad0.160_band0.140.npz"),
        BELL_ZARR,
    ),
    (
        "subtle_volume",
        Path("/mnt/data/umidata/ft/vtevy/freespace_field/subtle_cell0.0040_pad0.160_band0.140.npz"),
        SUBTLE_ZARR,
    ),
)

# Measured 2026-12-15. The writer refuses to drift by more than 1 mm.
EXPECT_APPROACH_MAX_M = {"bell_v4": 0.1359, "subtle": 0.0924, "wave_mold": 0.0251}


def approach_segment(sd: np.ndarray) -> np.ndarray:
    """Samples from the start until signed distance first drops under 5 mm."""
    sd = np.asarray(sd, dtype=np.float64).reshape(-1)
    hit = np.flatnonzero(sd < APPROACH_CUT_M)
    end = int(hit[0]) if len(hit) else len(sd)
    return sd[: max(end, 1)]


def _pad_band(blob) -> tuple[float, float]:
    if "pad" in blob.files:
        pad = float(np.asarray(blob["pad"]))
    elif "vertices" in blob.files:
        origin = np.asarray(blob["origin"], dtype=np.float64).reshape(3)
        cell = float(blob["cell"])
        extent = cell * (np.array(blob["grid"].shape[:3]) - 1)
        bbox = np.asarray(blob["vertices"], dtype=np.float64)
        pad = float(np.min((extent - (bbox.max(0) - bbox.min(0))) / 2.0))
    else:
        pad = SIM_PAD_M
    band = float(np.asarray(blob["band"])) if "band" in blob.files else SIM_BAND_M
    return pad, band


def coverage_report(field_npz, sd_samples) -> dict:
    """``stored`` is ``surface`` or ``volume``. ``inside_relaxed`` follows the band, not the clamp."""
    blob = np.load(field_npz)
    sd = np.asarray(sd_samples, dtype=np.float64).reshape(-1)
    approach_max = float(np.max(sd)) if len(sd) else float("nan")
    if "grid" not in blob.files:
        return {
            "stored": "surface",
            "cell_m": None,
            "pad_m": None,
            "band_m": None,
            "approach_max_m": approach_max,
            "inside_relaxed": np.zeros(len(sd), dtype=bool),
            "fraction_inside_relaxed": 0.0,
        }
    pad, band = _pad_band(blob)
    inside = np.abs(sd) < min(pad, band)
    return {
        "stored": "volume",
        "cell_m": float(blob["cell"]),
        "pad_m": pad,
        "band_m": band,
        "approach_max_m": approach_max,
        "inside_relaxed": inside,
        "fraction_inside_relaxed": float(np.mean(inside)) if len(sd) else 0.0,
    }


def _episode_sd(zarr_path: Path):
    import zarr

    root = zarr.open(str(zarr_path), mode="r")
    data = root["data"]
    names = sorted((k for k in data.keys() if str(k).startswith("episode")), key=lambda s: int(str(s).split("_")[-1]))
    for name in names:
        yield np.asarray(data[name]["mold_signed_distance_0"], dtype=np.float64).reshape(-1)


def _approach_stats(zarr_path: Path) -> tuple[np.ndarray, dict]:
    segments = [approach_segment(sd) for sd in _episode_sd(zarr_path)]
    starts = np.array([seg[0] for seg in segments])
    maxes = np.array([float(np.max(seg)) for seg in segments])
    stats = {
        "episodes": len(segments),
        "start_p50_m": float(np.percentile(starts, 50)),
        "start_p90_m": float(np.percentile(starts, 90)),
        "start_max_m": float(np.max(starts)),
        "approach_max_p50_m": float(np.percentile(maxes, 50)),
        "approach_max_p90_m": float(np.percentile(maxes, 90)),
        "approach_max_m": float(np.max(maxes)),
    }
    return np.concatenate(segments), stats


def _row(name: str, field: Path, samples: np.ndarray, stats: dict) -> dict:
    report = coverage_report(field, samples)
    report.pop("inside_relaxed")
    report["name"] = name
    report["field"] = str(field)
    report["approach"] = stats
    return report


def write_report(dest: Path = OUT) -> Path:
    bell_sd, bell_stats = _approach_stats(BELL_ZARR)
    subtle_sd, subtle_stats = _approach_stats(SUBTLE_ZARR)
    wave_sd, wave_stats = _approach_stats(SIM_ZARR)
    rows = [
        _row("bell_v4", BELL_FIELD, bell_sd, bell_stats),
        _row("subtle", SUBTLE_FIELD, subtle_sd, subtle_stats),
    ]
    for name in SIM_NAMES:
        path = SIM_DIR / f"{name}_cell0.0040_smooth0.040_length.npz"
        rows.append(_row(name, path, wave_sd, wave_stats))
    zarr_for = {"bell_v4_volume": (bell_sd, bell_stats), "subtle_volume": (subtle_sd, subtle_stats)}
    for name, path, _zarr in VOLUME_FIELDS:
        if not path.is_file():
            continue
        samples, stats = zarr_for[name]
        row = _row(name, path, samples, stats)
        if row["fraction_inside_relaxed"] < 1.0:
            raise RuntimeError(f"{name} leaves approach samples outside the relaxed band")
        rows.append(row)
    for row in rows:
        expect = EXPECT_APPROACH_MAX_M.get(row["name"])
        if expect is None:
            continue
        got = float(row["approach"]["approach_max_m"])
        if abs(got - expect) > 0.001:
            raise RuntimeError(f"{row['name']} approach max {got:.4f} m, expected {expect:.4f} m")
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "approach_cut_m": APPROACH_CUT_M,
        "sim_pad_m": SIM_PAD_M,
        "sim_band_m": SIM_BAND_M,
        "note": "cell 0.016 jitter grids are not the wipe_wave_v1 training field and are omitted",
        "fields": rows,
    }
    dest.write_text(json.dumps(payload, indent=2) + "\n")
    return dest


if __name__ == "__main__":
    path = write_report()
    print(path)
