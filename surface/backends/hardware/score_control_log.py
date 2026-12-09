#!/usr/bin/env python3
"""Score rollout zarrs in a control-log folder. Does not move the robot.

One row per trial. A trial is a zarr directory that contains horizon_0.
Contact is signed normal depth < 3 mm, the same cut the runner uses
(summarize_mold_rollout contact_sd_m). F_n is the outward-normal component
of the TCP force; positive means the surface pushes back. The band is
6 N <= F_n <= 40 N. Time weights are the gaps between policy queries.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import zarr

CONTACT_SD_M = 0.003
FN_LO = 6.0
FN_HI = 40.0
ORANGE = (
    "/home/boeing/umi_ft_ws/worktrees/UMI-FT-r1rel_local/"
    "surface/configs/extrinsics/layup_workcell_extrinsics_20261116_orange.yaml"
)


def _trials(folder: Path) -> list[Path]:
    if (folder / "horizon_0").is_dir():
        return [folder]
    found = []
    for child in sorted(folder.iterdir()):
        if child.is_dir() and (child / "horizon_0").is_dir():
            found.append(child)
    return found


def _horizons(root) -> list:
    names = [k for k in root.keys() if k.startswith("horizon_")]
    names.sort(key=lambda name: int(name.split("_", 1)[1]))
    return [root[name] for name in names]


def _series(root):
    times, wrench, pose = [], [], []
    for group in _horizons(root):
        if "wrench" not in group["action"] or "ts_pose_fb_0" not in group["obs_inference"]:
            continue
        times.append(float(group["meta"].attrs["hardware_time_s"]))
        wrench.append(np.asarray(group["action"]["wrench"], dtype=np.float64).reshape(-1)[:3])
        pose.append(np.asarray(group["obs_inference"]["ts_pose_fb_0"], dtype=np.float64).reshape(7))
    if not times:
        return None
    return (
        np.asarray(times, dtype=np.float64),
        np.stack(wrench),
        np.stack(pose),
    )


def _weights(times: np.ndarray) -> np.ndarray:
    if len(times) == 1:
        return np.ones(1, dtype=np.float64)
    gap = np.diff(times)
    gap = np.maximum(gap, 0.0)
    return np.concatenate([gap, gap[-1:]])


def score_trial(path: Path, field, T: np.ndarray) -> dict:
    from surface.labels.fixb_labels import pose7_to_Rp

    root = zarr.open(str(path), mode="r")
    series = _series(root)
    if series is None:
        raise RuntimeError(f"{path.name}: no wrench/pose horizons")
    times, force_tcp, pose = series
    R_base, p_base = pose7_to_Rp(pose)
    Rf = np.einsum("ij,njk->nik", T[:3, :3], R_base)
    pf = (T[:3, :3] @ p_base.T).T + T[:3, 3]
    query = field.query(pf)
    normal = np.asarray(query["R"], dtype=np.float64)[..., 2]
    depth = np.asarray(query["sd"], dtype=np.float64).reshape(-1)
    if getattr(field, "orientation_z_inward", False):
        normal = -normal
        depth = -depth
    force_fix = np.einsum("nij,nj->ni", Rf, force_tcp)
    fn = np.einsum("ni,ni->n", normal, force_fix)
    weight = _weights(times)
    contact = depth < CONTACT_SD_M
    in_band = contact & (fn >= FN_LO) & (fn <= FN_HI)
    contact_s = float(weight[contact].sum()) if contact.any() else 0.0
    band_s = float(weight[in_band].sum()) if in_band.any() else 0.0
    return {
        "name": path.name,
        "duration_s": float(times[-1] - times[0]),
        "band_fraction": (band_s / contact_s) if contact_s > 0 else float("nan"),
        "max_abs_f_n": float(np.linalg.norm(force_tcp, axis=1).max()),
        "depth_min_mm": float(depth.min() * 1000.0),
        "depth_max_mm": float(depth.max() * 1000.0),
        "n": int(len(times)),
        "n_contact": int(contact.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--field", default="", help="fixb_field.npz. Default: the zarr attr.")
    parser.add_argument(
        "--extrinsics",
        default=os.environ.get("UMIFT_WORKCELL_EXTRINSICS", ORANGE),
    )
    args = parser.parse_args()
    from surface.field.fixb_field import FixBMoldField
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics

    os.environ["UMIFT_WORKCELL_EXTRINSICS"] = str(args.extrinsics)
    T = load_workcell_extrinsics().T_fixture_from_right_base
    trials = _trials(args.folder)
    if not trials:
        raise SystemExit(f"no rollout zarr under {args.folder}")
    fields: dict[str, object] = {}

    def mold_for(path: Path):
        root = zarr.open(str(path), mode="r")
        chosen = args.field or str(root.attrs.get("mold_aware_field_npz", ""))
        if not chosen:
            raise SystemExit(f"{path.name}: no mold field. Pass --field.")
        if chosen not in fields:
            fields[chosen] = FixBMoldField(Path(chosen))
        return fields[chosen]

    print(
        f"contact: depth < {CONTACT_SD_M * 1000:.0f} mm    "
        f"band: {FN_LO:.0f}..{FN_HI:.0f} N along the outward normal    "
        f"extrinsics: {args.extrinsics}"
    )
    print(
        f"{'trial':<52} {'dur_s':>8} {'in_band':>8} {'max_|F|':>8} "
        f"{'dmin_mm':>8} {'dmax_mm':>8} {'n':>5} {'n_c':>5}"
    )
    for path in trials:
        row = score_trial(path, mold_for(path), T)
        band = "n/a" if np.isnan(row["band_fraction"]) else f"{row['band_fraction']:.3f}"
        print(
            f"{row['name']:<52} {row['duration_s']:8.1f} {band:>8} "
            f"{row['max_abs_f_n']:8.1f} {row['depth_min_mm']:8.1f} "
            f"{row['depth_max_mm']:8.1f} {row['n']:5d} {row['n_contact']:5d}"
        )


if __name__ == "__main__":
    main()
