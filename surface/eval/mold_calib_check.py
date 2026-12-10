#!/usr/bin/env python3
"""Read-only mold calibration check while the arm is jogged by hand.

Does not load a policy and does not send motion. Each sample is one RTDE
receive of the measured TCP, mapped with the runner's fixture extrinsics,
then passed through MoldAwareRuntime.fill_obs_raw (same tracked-foot query
and hop repair the policy uses).

Square the tool to the surface for the normal check. Tool +z should point
into the mold, along -normal. A layup scrape is tilted about 28 deg off
that axis and will fail the 5 deg check even when the mesh is right.

The six labels and their fixture-frame targets are in mold_calib_points.yaml.
Left is +Z, right is -Z, near is the +X end (closer to the right-arm base).

  source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-surface_frames
  conda activate pyrite
  python surface/eval/mold_calib_check.py --mold train
  python surface/eval/mold_calib_check.py --mold heldout --field /path/to/fixb_field.npz
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

_SURFACE_SCRIPTS = Path(__file__).resolve().parent
if str(_SURFACE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SURFACE_SCRIPTS))

from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
from surface.labels.fixb_labels import pose7_to_Rp
from surface.backends.hardware.mold_aware_runtime import DEFAULT_FIELD, DEFAULT_META, MoldAwareRuntime

# Policy mesh. The October v3.5 and stringer_data_v2_full copies are this file.
TRAIN_FIELD = DEFAULT_FIELD
# A field built from a scan that was not used to train. Not shipped; pass --field.
HELDOUT_FIELD = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/heldout_mold/shared/fixb_field.npz"
)
POINTS_PATH = Path(__file__).resolve().parents[1] / "configs" / "mold_calib_points.yaml"
# Flat master AprilTag -> fixture (Ry(180) @ Rx(-90)). Same matrix as
# frame_conventions.R_FIXTURE_MASTER_TAG. example_stringer.yaml stores tag
# translations in the master-tag frame.
R_FIXTURE_MASTER_TAG = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
DEFAULT_ROBOT_IP = "192.168.1.2"
DEFAULT_RTDE_PYTHON = Path("/home/boeing/keyence_scan_ws/.venv/bin/python")
SD_FAIL_MM = 3.0
NORMAL_FAIL_DEG = 5.0

TCP_RECORD_FIELDS = (
    "label",
    "unix_s",
    "base_x_m",
    "base_y_m",
    "base_z_m",
    "base_rx",
    "base_ry",
    "base_rz",
    "tcp_x_m",
    "tcp_y_m",
    "tcp_z_m",
    "foot_x_m",
    "foot_y_m",
    "foot_z_m",
    "sd_mm",
)

# These files stay as they are. A blue correction gets a new name.
PROTECTED_EXTRINSICS_NAMES = frozenset(
    {
        "layup_workcell_extrinsics.yaml",
        "layup_workcell_extrinsics_20261116_orange.yaml",
        "layup_workcell_extrinsics_20261116_manual.yaml",
        "layup_workcell_extrinsics_20261116_approx.yaml",
        "layup_workcell_extrinsics_20261202_blue_eye.yaml",
    }
)


def refuse_protected_extrinsics(path: Path) -> None:
    """Raise if ``path`` is an existing calibration yaml this fit must not replace."""
    path = Path(path)
    if path.name in PROTECTED_EXTRINSICS_NAMES:
        raise RuntimeError(f"refusing to write {path.name}; choose a new filename")


def nudged_extrinsics_path(directory: Path, when: datetime) -> Path:
    """One new yaml for a slider nudge. Never blue_eye, and never an existing file."""
    directory = Path(directory)
    name = f"layup_workcell_extrinsics_{when.strftime('%Y%m%d_%H%M%S')}.yaml"
    path = directory / name
    refuse_protected_extrinsics(path)
    if path.exists():
        raise RuntimeError(f"refusing to overwrite {path}")
    return path


def ensure_tcp_record(path: Path) -> Path:
    """Create a new touch file, or keep appending to one that already has the header."""
    path = Path(path).expanduser().resolve()
    refuse_protected_extrinsics(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        with open(path, "w", newline="") as handle:
            csv.DictWriter(handle, fieldnames=TCP_RECORD_FIELDS).writeheader()
    return path


def tcp_record_row(label: str, tcp6: np.ndarray, sample: dict) -> dict:
    """One touch: raw right-base TCP, fixture TCP, and the mesh foot under the current map."""
    tcp6 = np.asarray(tcp6, dtype=np.float64).reshape(6)
    tcp = np.asarray(sample["tcp_fix_m"], dtype=np.float64).reshape(3)
    foot = np.asarray(sample["foot_m"], dtype=np.float64).reshape(3)
    return {
        "label": str(label),
        "unix_s": f"{datetime.now().timestamp():.3f}",
        "base_x_m": f"{tcp6[0]:.8f}",
        "base_y_m": f"{tcp6[1]:.8f}",
        "base_z_m": f"{tcp6[2]:.8f}",
        "base_rx": f"{tcp6[3]:.8f}",
        "base_ry": f"{tcp6[4]:.8f}",
        "base_rz": f"{tcp6[5]:.8f}",
        "tcp_x_m": f"{tcp[0]:.8f}",
        "tcp_y_m": f"{tcp[1]:.8f}",
        "tcp_z_m": f"{tcp[2]:.8f}",
        "foot_x_m": f"{foot[0]:.8f}",
        "foot_y_m": f"{foot[1]:.8f}",
        "foot_z_m": f"{foot[2]:.8f}",
        "sd_mm": f"{float(sample['sd_m']) * 1e3:.4f}",
    }


def append_tcp_record(path: Path, row: dict) -> None:
    with open(path, "a", newline="") as handle:
        csv.DictWriter(handle, fieldnames=TCP_RECORD_FIELDS).writerow(row)


def format_tcp_save(label: str, row: dict, path: Path) -> str:
    """One line a person can read after a touch is on disk."""
    base = [float(row[key]) for key in ("base_x_m", "base_y_m", "base_z_m")]
    tcp = [float(row[key]) for key in ("tcp_x_m", "tcp_y_m", "tcp_z_m")]
    return (
        f"saved {label}  "
        f"base_tcp_m=[{base[0]:+.4f} {base[1]:+.4f} {base[2]:+.4f}]  "
        f"fixture_tcp_m=[{tcp[0]:+.4f} {tcp[1]:+.4f} {tcp[2]:+.4f}]  "
        f"sd={float(row['sd_mm']):+.1f} mm  {path}"
    )


def load_tcp_record(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 3:
        raise RuntimeError(f"{path} has {len(rows)} touches; need at least 3")
    return rows


def filter_tcp_rows(
    rows: list[dict],
    drop_labels: tuple[str, ...] = (),
    drop_unix: tuple[float, ...] = (),
) -> tuple[list[dict], list[dict]]:
    """Split out named labels and exact timestamps. The second crown_center is a timestamp."""
    labels = {item.strip() for item in drop_labels if str(item).strip()}
    stamps = [float(item) for item in drop_unix]
    kept: list[dict] = []
    dropped: list[dict] = []
    for row in rows:
        stamp = float(row["unix_s"])
        hit_stamp = any(abs(stamp - item) < 1e-3 for item in stamps)
        if row["label"].strip() in labels or hit_stamp:
            dropped.append(row)
        else:
            kept.append(row)
    if len(kept) < 3:
        raise RuntimeError(f"{len(kept)} touches left after the drop; need at least 3")
    return kept, dropped


def nudge_fixture_transform(
    T_fixture_from_base: np.ndarray,
    translation_m: np.ndarray,
    yaw_deg: float,
    center: np.ndarray,
) -> np.ndarray:
    """Yaw about fixture +Y through ``center``, then add a fixture-frame translation."""
    yaw = np.radians(float(yaw_deg))
    cosine, sine = float(np.cos(yaw)), float(np.sin(yaw))
    rotation = np.array(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float64,
    )
    center = np.asarray(center, dtype=np.float64).reshape(3)
    shift = np.asarray(translation_m, dtype=np.float64).reshape(3)
    out = np.array(T_fixture_from_base, dtype=np.float64, copy=True)
    out[:3, :3] = rotation @ out[:3, :3]
    out[:3, 3] = rotation @ out[:3, 3] + center - rotation @ center + shift
    return out


def _rotation_angle_deg(rot: np.ndarray) -> float:
    trace = float(np.trace(np.asarray(rot, dtype=np.float64)))
    return float(np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))))


def _mapped_tcp_and_foot(base_xyz: np.ndarray, T_fixture_from_base: np.ndarray, query_foot) -> tuple[np.ndarray, np.ndarray]:
    base_xyz = np.asarray(base_xyz, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(T_fixture_from_base, dtype=np.float64)
    hom = np.concatenate([base_xyz, np.ones((len(base_xyz), 1))], axis=1)
    tcp = (T @ hom.T).T[:, :3]
    feet = np.stack([np.asarray(query_foot(p), dtype=np.float64).reshape(3) for p in tcp])
    return tcp, feet


def _translate_onto_feet(base_xyz, T_fixture_from_base, query_foot):
    """Iterate the mean TCP-to-foot gap. Closest points move, so one shift is not enough."""
    T = np.array(T_fixture_from_base, dtype=np.float64)
    for _ in range(8):
        tcp, feet = _mapped_tcp_and_foot(base_xyz, T, query_foot)
        T[:3, 3] = T[:3, 3] + (feet - tcp).mean(axis=0)
    tcp, feet = _mapped_tcp_and_foot(base_xyz, T, query_foot)
    resid = tcp - feet
    rms = float(np.sqrt(np.mean(np.sum(resid * resid, axis=1))))
    return T, resid, rms


def _yaw180_about(T_fixture_from_base: np.ndarray, center: np.ndarray) -> np.ndarray:
    """180 deg about fixture +Y, through ``center``. +Y is down, so this is a yaw."""
    yaw = np.diag([-1.0, 1.0, -1.0])
    center = np.asarray(center, dtype=np.float64).reshape(3)
    out = np.array(T_fixture_from_base, dtype=np.float64, copy=True)
    out[:3, :3] = yaw @ out[:3, :3]
    out[:3, 3] = yaw @ out[:3, 3] + center - yaw @ center
    return out


def fit_fixture_correction(
    base_xyz: np.ndarray,
    T_fixture_from_base: np.ndarray,
    query_foot,
    rot_gain_m: float = 0.001,
    max_rot_deg: float = 5.0,
    yaw180: bool = False,
) -> dict:
    """Move the fixture frame so the recorded TCPs sit on the mesh.

    Translation is the mean gap, iterated because the closest point moves.
    A rotation about the touch centroid is kept only when it is under
    ``max_rot_deg`` and cuts the RMS by more than ``rot_gain_m``.
    ``yaw180`` also tries a 180 deg yaw about fixture +Y through the touch
    centroid, then the same translation. That candidate replaces the
    translation when it cuts the RMS by more than ``rot_gain_m``.
    """
    original = np.array(T_fixture_from_base, dtype=np.float64)
    tcp0, feet0 = _mapped_tcp_and_foot(base_xyz, original, query_foot)
    before = tcp0 - feet0
    T, trans_resid, trans_rms = _translate_onto_feet(base_xyz, original, query_foot)
    rigid = kabsch_rigid(*_mapped_tcp_and_foot(base_xyz, T, query_foot))
    angle_deg = _rotation_angle_deg(rigid["R"])
    use_rotation = angle_deg <= float(max_rot_deg) and rigid["rms_m"] + float(rot_gain_m) < trans_rms
    applied = False
    if use_rotation:
        rot = np.asarray(rigid["R"], dtype=np.float64)
        shift = np.asarray(rigid["t_m"], dtype=np.float64)
        rotated = np.array(T, copy=True)
        rotated[:3, :3] = rot @ T[:3, :3]
        rotated[:3, 3] = rot @ T[:3, 3] + shift
        tcp_r, feet_r = _mapped_tcp_and_foot(base_xyz, rotated, query_foot)
        rot_resid = tcp_r - feet_r
        rot_rms = float(np.sqrt(np.mean(np.sum(rot_resid * rot_resid, axis=1))))
        if rot_rms + float(rot_gain_m) < trans_rms:
            T = rotated
            trans_resid = rot_resid
            trans_rms = rot_rms
            applied = True
    yaw_rms = None
    yaw_applied = False
    if yaw180:
        center = tcp0.mean(axis=0)
        spun = _yaw180_about(original, center)
        T_yaw, yaw_resid, yaw_rms = _translate_onto_feet(base_xyz, spun, query_foot)
        if yaw_rms + float(rot_gain_m) < trans_rms:
            T = T_yaw
            trans_resid = yaw_resid
            trans_rms = yaw_rms
            applied = True
            yaw_applied = True
            angle_deg = 180.0
    rms_before = float(np.sqrt(np.mean(np.sum(before * before, axis=1))))
    return {
        "T_fixture_from_right_base": T,
        "translation_m": T[:3, 3] - original[:3, 3],
        "rotation_deg": angle_deg if applied else 0.0,
        "rotation_applied": applied,
        "rotation_candidate_deg": angle_deg,
        "yaw180_applied": yaw_applied,
        "yaw180_rms_m": yaw_rms,
        "before_m": before,
        "after_m": trans_resid,
        "rms_before_m": rms_before,
        "rms_after_m": trans_rms,
    }


def write_extrinsics_yaml(source_raw: dict, T_fixture_from_right_base: np.ndarray, path: Path, note: str) -> None:
    """Write a new yaml. The arm-to-arm block is copied. The orange file is not a legal target."""
    path = Path(path).expanduser().resolve()
    refuse_protected_extrinsics(path)
    T_fix = np.asarray(T_fixture_from_right_base, dtype=np.float64)
    T_right_from_fix = np.linalg.inv(T_fix)
    T_right_from_scanner = np.asarray(source_raw["T_right_base_from_scanner_base"], dtype=np.float64)
    T_scanner_from_right = np.linalg.inv(T_right_from_scanner)
    T_scanner_from_fix = T_scanner_from_right @ T_right_from_fix
    out = dict(source_raw)
    out["T_right_base_from_fixture"] = T_right_from_fix.tolist()
    out["T_scanner_base_from_fixture"] = T_scanner_from_fix.tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        handle.write(note.rstrip() + "\n")
        yaml.safe_dump(out, handle, sort_keys=False)


CSV_FIELDS = (
    "label",
    "unix_s",
    "sd_mm",
    "foot_x_mm",
    "foot_y_mm",
    "foot_z_mm",
    "n_x",
    "n_y",
    "n_z",
    "angle_n_toolz_deg",
    "normal_error_deg",
    "tcp_x_mm",
    "tcp_y_mm",
    "tcp_z_mm",
    "offset_x_mm",
    "offset_y_mm",
    "offset_z_mm",
    "passed",
    "spot_warn",
    "spot_dist_mm",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_points(path: Path = POINTS_PATH) -> dict:
    """Labels, axis definitions, and per-mold expected xyz."""
    raw = yaml.safe_load(Path(path).read_text())
    points = []
    for item in raw["points"]:
        points.append(
            {
                "label": str(item["label"]),
                "description": str(item["description"]),
                "train_xyz_m": np.asarray(item["train_xyz_m"], dtype=np.float64).reshape(3),
                "heldout_xyz_m": np.asarray(item["heldout_xyz_m"], dtype=np.float64).reshape(3),
            }
        )
    return {
        "spot_warn_mm": float(raw["spot_warn_mm"]),
        "stringer_axis": np.asarray(raw["stringer_axis"], dtype=np.float64).reshape(3),
        "across_axis": np.asarray(raw["across_axis"], dtype=np.float64).reshape(3),
        "crown_normal": np.asarray(raw["crown_normal"], dtype=np.float64).reshape(3),
        "points": points,
    }


def tag_poses_in_fixture(config_path: Path) -> list[dict]:
    """AprilTag origins in the fixture frame, sorted by tag id.

    ``example_stringer.yaml`` translations are in the master-tag frame.
    Every tag there is aligned with the master tag, so each fixture rotation
    is ``R_FIXTURE_MASTER_TAG``.
    """
    raw = yaml.safe_load(Path(config_path).read_text())
    poses = []
    for tid, pose in raw["tags"]["poses"].items():
        p_tag = np.asarray(pose["translation"], dtype=np.float64).reshape(3)
        poses.append(
            {
                "id": int(tid),
                "xyz_m": R_FIXTURE_MASTER_TAG @ p_tag,
                "R": R_FIXTURE_MASTER_TAG.copy(),
            }
        )
    poses.sort(key=lambda item: item["id"])
    return poses


def expected_xyz(point: dict, mold: str) -> np.ndarray:
    key = "heldout_xyz_m" if mold == "heldout" else "train_xyz_m"
    return np.asarray(point[key], dtype=np.float64).reshape(3)


def pose7_base_to_fixture(pose7: np.ndarray, T_fixture_from_base: np.ndarray) -> np.ndarray:
    """Same map as umift_env_runner.pose7_batch_to_fixture (right_base → fixture)."""
    from surface.labels.fixb_labels import Rp_to_pose7, pose7_to_Rp

    pose7 = np.asarray(pose7, dtype=np.float64)
    flat = pose7.reshape(-1, 7)
    R, p = pose7_to_Rp(flat)
    T = np.asarray(T_fixture_from_base, dtype=np.float64)
    Rf = np.einsum("ij,njk->nik", T[:3, :3], R)
    pf = (T[:3, :3] @ p.T).T + T[:3, 3]
    return Rp_to_pose7(Rf, pf).reshape(pose7.shape)


def resolve_field(mold: str, field: Optional[Path]) -> Path:
    if field is not None:
        return Path(field).expanduser().resolve()
    if mold == "train":
        return Path(TRAIN_FIELD)
    if mold == "heldout":
        return Path(HELDOUT_FIELD)
    raise ValueError(f"unknown mold {mold!r}")


def rotvec_to_pose7(tcp6: np.ndarray) -> np.ndarray:
    """UR getActualTCPPose [x,y,z,rx,ry,rz] -> pose7 [x,y,z,qw,qx,qy,qz].

    Matches URRTDE::getCartesian, which stores RUT::aa2quat (w, x, y, z).
    """
    tcp6 = np.asarray(tcp6, dtype=np.float64).reshape(6)
    rxryrz = tcp6[3:6]
    angle = float(np.linalg.norm(rxryrz))
    quat = np.zeros(4, dtype=np.float64)
    quat[0] = np.cos(angle / 2.0)
    if angle > 1e-12:
        quat[1:] = np.sin(angle / 2.0) * (rxryrz / angle)
    return np.concatenate([tcp6[:3], quat])


def normal_error_deg(normal: np.ndarray, tool_z: np.ndarray) -> tuple[float, float]:
    """Angle between normal and tool z, and the error from pressing along -normal."""
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    z = np.asarray(tool_z, dtype=np.float64).reshape(3)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    angle = float(np.degrees(np.arccos(np.clip(np.dot(n, z), -1.0, 1.0))))
    error = float(np.degrees(np.arccos(np.clip(np.dot(-n, z), -1.0, 1.0))))
    return angle, error


def point_passed(sd_mm: float, normal_err_deg: float, sd_fail_mm: float, normal_fail_deg: float) -> bool:
    return abs(sd_mm) <= sd_fail_mm and normal_err_deg <= normal_fail_deg


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _omega_cross_cols(d: np.ndarray) -> np.ndarray:
    """Columns so that M @ ω = ω × d."""
    x, y, z = np.asarray(d, dtype=np.float64).reshape(3)
    return np.array(
        [[0.0, z, -y], [-z, 0.0, x], [y, -x, 0.0]],
        dtype=np.float64,
    )


def fit_rigid_offset(
    feet_m: np.ndarray,
    tcp_m: np.ndarray,
    stringer_axis: np.ndarray,
    across_axis: np.ndarray,
    crown_normal: np.ndarray,
) -> dict:
    """Small rigid map tcp ≈ foot + t + ω × (foot - centroid).

    t is the translation of the foot centroid. Yaw is ω about the crown normal.
    """
    feet_m = np.asarray(feet_m, dtype=np.float64).reshape(-1, 3)
    tcp_m = np.asarray(tcp_m, dtype=np.float64).reshape(-1, 3)
    center = feet_m.mean(axis=0)
    blocks = []
    rhs = []
    for foot, tcp in zip(feet_m, tcp_m):
        blocks.append(np.concatenate([np.eye(3), _omega_cross_cols(foot - center)], axis=1))
        rhs.append(tcp - foot)
    sol, *_ = np.linalg.lstsq(np.vstack(blocks), np.concatenate(rhs), rcond=None)
    t = np.asarray(sol[:3], dtype=np.float64)
    omega = np.asarray(sol[3:], dtype=np.float64)
    pred = feet_m + t + np.cross(omega, feet_m - center)
    resid = tcp_m - pred
    resid_rms = float(np.sqrt(np.mean(np.sum(resid * resid, axis=1))))
    crown = _unit(crown_normal)
    return {
        "t_m": t,
        "omega_rad": omega,
        "resid_rms_m": resid_rms,
        "along_m": float(np.dot(t, _unit(stringer_axis))),
        "across_m": float(np.dot(t, _unit(across_axis))),
        "crown_m": float(np.dot(t, crown)),
        "yaw_deg": float(np.degrees(np.dot(omega, crown))),
        "center_m": center,
    }


PATCH_RADIUS_M = 0.060


def closest_on_patch(
    tcp_m: np.ndarray,
    target_m: np.ndarray,
    vertices: np.ndarray,
    radius_m: float = PATCH_RADIUS_M,
) -> Optional[np.ndarray]:
    """Closest mesh vertex to the TCP inside the labeled target's neighborhood.

    The global closest point can slide onto another face. Vertices farther
    than ``radius_m`` from the labeled target are ignored.
    """
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tcp_m = np.asarray(tcp_m, dtype=np.float64).reshape(3)
    target_m = np.asarray(target_m, dtype=np.float64).reshape(3)
    patch = vertices[np.linalg.norm(vertices - target_m, axis=1) <= float(radius_m)]
    if patch.shape[0] == 0:
        return None
    return patch[np.argmin(np.linalg.norm(patch - tcp_m, axis=1))].copy()


def kabsch_rigid(src_m: np.ndarray, dst_m: np.ndarray) -> dict:
    """Rigid map dst ≈ R @ src + t. Residual is dst - predicted."""
    src_m = np.asarray(src_m, dtype=np.float64).reshape(-1, 3)
    dst_m = np.asarray(dst_m, dtype=np.float64).reshape(-1, 3)
    center_src = src_m.mean(axis=0)
    center_dst = dst_m.mean(axis=0)
    cov = (src_m - center_src).T @ (dst_m - center_dst)
    u_mat, _s, vt = np.linalg.svd(cov)
    rot = vt.T @ u_mat.T
    if np.linalg.det(rot) < 0:
        vt = vt.copy()
        vt[-1] *= -1.0
        rot = vt.T @ u_mat.T
    trans = center_dst - rot @ center_src
    predicted = (rot @ src_m.T).T + trans
    resid = dst_m - predicted
    per = np.linalg.norm(resid, axis=1)
    return {
        "R": rot,
        "t_m": trans,
        "resid_m": resid,
        "resid_norm_m": per,
        "rms_m": float(np.sqrt(np.mean(per * per))),
    }


def spot_distance_mm(foot_m: np.ndarray, expected_m: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(foot_m) - np.asarray(expected_m)) * 1e3)


def measure_contact(runtime, T_fixture_from_base: np.ndarray, pose7_base: np.ndarray) -> dict:
    """One live sample through the runner's fixture map and fill_obs_raw."""
    pose7_base = np.asarray(pose7_base, dtype=np.float64).reshape(7)
    pose_fix = np.asarray(
        pose7_base_to_fixture(pose7_base, T_fixture_from_base), dtype=np.float64
    ).reshape(7)
    obs = {"ts_pose_fb_0": pose_fix.reshape(1, 7)}
    filled = runtime.fill_obs_raw(obs, robot_id=0)
    R_tool, p_fix = pose7_to_Rp(pose_fix.reshape(1, 7))
    normal = np.asarray(filled["normal"][-1], dtype=np.float64)
    foot = np.asarray(filled["x_s"][-1], dtype=np.float64)
    sd_m = float(filled["sd"][-1])
    angle, err = normal_error_deg(normal, R_tool[0, :, 2])
    return {
        "sd_m": sd_m,
        "foot_m": foot,
        "normal": normal,
        "angle_n_toolz_deg": angle,
        "normal_error_deg": err,
        "tcp_fix_m": p_fix[0],
        "offset_m": p_fix[0] - foot,
    }


def read_tcp6_via_rtde(python: Path, robot_ip: str) -> np.ndarray:
    """Actual TCP from RTDE receive only. Does not construct a control interface."""
    import subprocess

    code = (
        "from rtde_receive import RTDEReceiveInterface\n"
        f"r = RTDEReceiveInterface(hostname={robot_ip!r})\n"
        "p = r.getActualTCPPose()\n"
        "print(','.join(str(x) for x in p))\n"
        "r.disconnect()\n"
    )
    proc = subprocess.run(
        [str(python), "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"RTDE receive failed for {robot_ip}: {proc.stderr.strip()}"
        )
    vals = [float(x) for x in proc.stdout.strip().split(",") if x.strip()]
    if len(vals) != 6:
        raise RuntimeError(f"Expected 6 TCP values, got {vals!r}")
    return np.asarray(vals, dtype=np.float64)


def _fmt_vec(v_mm) -> str:
    return " ".join(f"{float(x):+8.2f}" for x in np.asarray(v_mm).reshape(-1))


def print_sample(label: str, row: dict, passed: bool) -> None:
    flag = "PASS" if passed else "FAIL"
    print(
        f"{label}  {flag}  sd={float(row['sd_mm']):+.2f} mm  "
        f"normal_error={float(row['normal_error_deg']):.2f} deg"
    )
    print(
        "  foot fixture mm:    "
        + _fmt_vec([row["foot_x_mm"], row["foot_y_mm"], row["foot_z_mm"]])
    )
    print(
        "  normal fixture:     "
        + _fmt_vec([row["n_x"], row["n_y"], row["n_z"]])
    )
    print(f"  angle(n, tool z):   {float(row['angle_n_toolz_deg']):.2f} deg")


def print_summary(rows: list[dict], catalog: dict) -> None:
    if not rows:
        print("No points recorded.")
        return
    n_pass = sum(1 for r in rows if r["passed"] == "yes")
    n_warn = sum(1 for r in rows if r.get("spot_warn") == "yes")
    feet = np.array(
        [[r["foot_x_mm"], r["foot_y_mm"], r["foot_z_mm"]] for r in rows],
        dtype=np.float64,
    ) / 1000.0
    tcp = np.array(
        [[r["tcp_x_mm"], r["tcp_y_mm"], r["tcp_z_mm"]] for r in rows],
        dtype=np.float64,
    ) / 1000.0
    fit = fit_rigid_offset(
        feet,
        tcp,
        catalog["stringer_axis"],
        catalog["across_axis"],
        catalog["crown_normal"],
    )
    print(f"\n{len(rows)} points  pass={n_pass}  fail={len(rows) - n_pass}  spot_warn={n_warn}")
    print(f"rigid residual rms mm:                 {fit['resid_rms_m'] * 1e3:.2f}")
    print(f"along stringer (+X, near) mm:          {fit['along_m'] * 1e3:+.2f}")
    print(f"across stringer (+Z, left) mm:         {fit['across_m'] * 1e3:+.2f}")
    print(f"crown normal (-Y, up) mm:              {fit['crown_m'] * 1e3:+.2f}")
    print(f"yaw about crown normal deg:            {fit['yaw_deg']:+.3f}")
    print(
        "Along / across / crown are the translation of the foot centroid. "
        "A large residual means the six points are not one rigid offset."
    )


def row_from_sample(label: str, sample: dict, passed: bool, spot_dist_mm: float, spot_warn: bool) -> dict:
    foot = sample["foot_m"] * 1e3
    tcp = sample["tcp_fix_m"] * 1e3
    offset = sample["offset_m"] * 1e3
    return {
        "label": label,
        "unix_s": f"{datetime.now().timestamp():.3f}",
        "sd_mm": f"{sample['sd_m'] * 1e3:.4f}",
        "foot_x_mm": f"{foot[0]:.3f}",
        "foot_y_mm": f"{foot[1]:.3f}",
        "foot_z_mm": f"{foot[2]:.3f}",
        "n_x": f"{sample['normal'][0]:.6f}",
        "n_y": f"{sample['normal'][1]:.6f}",
        "n_z": f"{sample['normal'][2]:.6f}",
        "angle_n_toolz_deg": f"{sample['angle_n_toolz_deg']:.3f}",
        "normal_error_deg": f"{sample['normal_error_deg']:.3f}",
        "tcp_x_mm": f"{tcp[0]:.3f}",
        "tcp_y_mm": f"{tcp[1]:.3f}",
        "tcp_z_mm": f"{tcp[2]:.3f}",
        "offset_x_mm": f"{offset[0]:.3f}",
        "offset_y_mm": f"{offset[1]:.3f}",
        "offset_z_mm": f"{offset[2]:.3f}",
        "passed": "yes" if passed else "no",
        "spot_warn": "yes" if spot_warn else "no",
        "spot_dist_mm": f"{spot_dist_mm:.2f}",
    }


def _print_banner(field_path: Path, extrinsics_path: str, sd_fail_mm: float, normal_fail_deg: float) -> None:
    meta = field_path.with_suffix(".json")
    print(f"mesh:       {field_path}")
    print(f"mesh sha256:{sha256_file(field_path)}")
    if meta.is_file():
        print(f"mesh json:  {meta}")
    print(f"extrinsics: {extrinsics_path}")
    print(f"extrinsics sha256: {sha256_file(Path(extrinsics_path))}")
    print(
        f"fail if |signed distance| > {sd_fail_mm:.1f} mm "
        f"or tool +z is more than {normal_fail_deg:.1f} deg from -normal."
    )
    print("Square the tool to the surface. This script does not move the arm.")


def _query_foot(runtime, point_m: np.ndarray) -> np.ndarray:
    queried = runtime.field.query(np.asarray(point_m, dtype=np.float64).reshape(1, 3))
    return np.asarray(queried["x_s"], dtype=np.float64).reshape(3)


def record_tcp_session(args, runtime, extrinsics, path: Path) -> int:
    """Append one measured TCP per label. The file is new; orange yaml is untouched."""
    path = ensure_tcp_record(path)
    print(f"tcp record: {path}")
    print(
        "Touch the blue part. Type a label and press Enter. "
        "Suggested: crown_center, x_near, x_far, crown_left, crown_right. q finishes."
    )
    print("This opens one RTDE receive per touch. Do not leave the viser viewer running.")
    count = 0
    while True:
        try:
            label = input("label> ").strip()
        except EOFError:
            break
        if label.lower() in {"q", "quit", "exit"}:
            break
        if label == "":
            print("Need a label.")
            continue
        tcp6 = read_tcp6_via_rtde(args.rtde_python, args.robot_ip)
        sample = measure_contact(
            runtime, extrinsics.T_fixture_from_right_base, rotvec_to_pose7(tcp6)
        )
        row = tcp_record_row(label, tcp6, sample)
        append_tcp_record(path, row)
        count += 1
        gap_mm = (
            np.asarray(sample["tcp_fix_m"], dtype=np.float64)
            - np.asarray(sample["foot_m"], dtype=np.float64)
        ) * 1e3
        print(format_tcp_save(label, row, path))
        print(f"  tcp-foot mm {_fmt_vec(gap_mm)}")
    print(f"recorded {count}  {path}")
    return 0


def fit_tcp_file(
    csv_path: Path,
    field_path: Path,
    source_yaml: Path,
    out_path: Path,
    yaw180: bool = False,
    max_rot_deg: float = 5.0,
    drop_labels: tuple[str, ...] = (),
    drop_unix: tuple[float, ...] = (),
) -> int:
    """Fit a blue-only extrinsics yaml from a TCP record. Does not open the robot."""
    refuse_protected_extrinsics(out_path)
    if Path(out_path).expanduser().resolve() == Path(source_yaml).expanduser().resolve():
        raise RuntimeError("fit output is the same file as --from")
    loaded = load_tcp_record(csv_path)
    rows, dropped = filter_tcp_rows(loaded, drop_labels, drop_unix)
    if dropped:
        print("dropped:")
        for row in dropped:
            print(f"  {row['label']}  unix={row['unix_s']}  sd={float(row['sd_mm']):+.1f} mm")
    base = np.array(
        [[float(row[k]) for k in ("base_x_m", "base_y_m", "base_z_m")] for row in rows],
        dtype=np.float64,
    )
    labels = [row["label"] for row in rows]
    extrinsics = load_workcell_extrinsics(str(source_yaml))
    meta_path = field_path.with_name("fixb_meta.json")
    if not meta_path.is_file():
        meta_path = DEFAULT_META
    runtime = MoldAwareRuntime.from_assets(
        run_type="r1_world_world",
        field_path=field_path,
        meta_path=meta_path,
        dry_run=True,
    )
    fit = fit_fixture_correction(
        base,
        extrinsics.T_fixture_from_right_base,
        lambda point: _query_foot(runtime, point),
        yaw180=yaw180,
        max_rot_deg=max_rot_deg,
    )
    print(f"points: {len(rows)}")
    yaw_txt = "not tried"
    if fit["yaw180_rms_m"] is not None:
        yaw_txt = (
            f"{'applied' if fit['yaw180_applied'] else 'rejected'} "
            f"rms {fit['yaw180_rms_m'] * 1e3:.2f} mm"
        )
    print(
        f"translation mm: {_fmt_vec(fit['translation_m'] * 1e3)}  "
        f"rotation {'applied' if fit['rotation_applied'] else 'not applied'} "
        f"{fit['rotation_deg']:.3f} deg"
        f"  (candidate {fit['rotation_candidate_deg']:.3f} deg)"
        f"  yaw180 {yaw_txt}"
    )
    print(f"rms mm: {fit['rms_before_m'] * 1e3:.2f} -> {fit['rms_after_m'] * 1e3:.2f}")
    print(f"{'label':<16} {'before mm':>28} {'after mm':>28}")
    for label, before, after in zip(labels, fit["before_m"], fit["after_m"]):
        print(
            f"{label:<16} {_fmt_vec(before * 1e3)}  {_fmt_vec(after * 1e3)}  "
            f"(| {_fmt_vec([np.linalg.norm(before)*1e3])} -> {_fmt_vec([np.linalg.norm(after)*1e3])})"
        )
    if dropped:
        drop_base = np.array(
            [[float(row[k]) for k in ("base_x_m", "base_y_m", "base_z_m")] for row in dropped],
            dtype=np.float64,
        )
        drop_tcp, drop_feet = _mapped_tcp_and_foot(
            drop_base,
            fit["T_fixture_from_right_base"],
            lambda point: _query_foot(runtime, point),
        )
        print("excluded, under the fitted map:")
        for row, gap in zip(dropped, drop_tcp - drop_feet):
            print(
                f"  {row['label']:<22} {_fmt_vec(gap * 1e3)}  "
                f"| {_fmt_vec([np.linalg.norm(gap) * 1e3])}"
            )
    note = (
        f"# Blue mold extrinsics, fit {datetime.now().strftime('%Y-%m-%d')} from {csv_path.name}.\n"
        f"# Parent: {source_yaml}\n"
        f"# Translation of T_fixture_from_right_base, mm: "
        f"{_fmt_vec(fit['translation_m'] * 1e3).strip()}\n"
        f"# Rotation {'applied' if fit['rotation_applied'] else 'not applied'}, "
        f"{fit['rotation_deg']:.3f} deg (limit {max_rot_deg:.1f}). "
        f"RMS mm {fit['rms_before_m'] * 1e3:.2f} -> {fit['rms_after_m'] * 1e3:.2f}.\n"
        f"# Kept {len(rows)} of {len(loaded)}. Dropped: "
        + ", ".join(f"{row['label']}@{row['unix_s']}" for row in dropped)
        + "\n"
        "# Orange and training-mold yamls are not modified.\n"
        "# Convention: column vectors, v_a = T_a<-b @ v_b; units in meters.\n"
    )
    write_extrinsics_yaml(extrinsics.raw, fit["T_fixture_from_right_base"], out_path, note)
    print(f"wrote {Path(out_path).expanduser().resolve()}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mold", choices=("train", "heldout"), default="train")
    parser.add_argument(
        "--field",
        type=Path,
        default=None,
        help="fixb_field.npz. Overrides --mold. Use this for a held-out mesh.",
    )
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument(
        "--record-tcp",
        type=Path,
        default=None,
        help="Append each labeled touch to this new CSV. Does not write an extrinsics yaml.",
    )
    parser.add_argument(
        "--fit-tcp",
        type=Path,
        default=None,
        help="Fit a blue extrinsics yaml from a --record-tcp CSV. Does not open the robot.",
    )
    parser.add_argument(
        "--from",
        dest="source_yaml",
        type=Path,
        default=None,
        help="Parent extrinsics yaml. Required with --fit-tcp.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="New extrinsics yaml. Refuses the orange and training-mold names.",
    )
    parser.add_argument(
        "--yaw-180",
        action="store_true",
        help="Also try a 180 deg yaw about fixture +Y, then translation. Kept only if it beats translation by more than 1 mm.",
    )
    parser.add_argument(
        "--max-rot-deg",
        type=float,
        default=5.0,
        help="Largest extra rotation kept after the translation. Default 5.",
    )
    parser.add_argument(
        "--drop-label",
        action="append",
        default=[],
        help="Drop every row with this label. Repeat for more than one label.",
    )
    parser.add_argument(
        "--drop-unix",
        action="append",
        default=[],
        help="Drop the row with this unix_s. Use this when two rows share a label.",
    )
    parser.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP)
    parser.add_argument("--rtde-python", type=Path, default=DEFAULT_RTDE_PYTHON)
    parser.add_argument("--sd-mm", type=float, default=SD_FAIL_MM)
    parser.add_argument("--normal-deg", type=float, default=NORMAL_FAIL_DEG)
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Print the mesh and extrinsics paths and hashes, then exit.",
    )
    args = parser.parse_args(argv)

    field_path = resolve_field(args.mold, args.field)
    if not field_path.is_file():
        print(f"Mold field not found: {field_path}", file=sys.stderr)
        if args.mold == "heldout" and args.field is None:
            print(
                "There is no held-out fixb_field.npz yet. The train, October, "
                "and stringer_data_v2_full copies are the same file. "
                "Pass --field /path/to/fixb_field.npz.",
                file=sys.stderr,
            )
        return 1

    if args.fit_tcp is not None and args.record_tcp is not None:
        print("Pass only one of --record-tcp and --fit-tcp.", file=sys.stderr)
        return 1
    if args.fit_tcp is not None:
        if args.source_yaml is None or args.out is None:
            print("--fit-tcp needs --from and --out.", file=sys.stderr)
            return 1
        return fit_tcp_file(
            args.fit_tcp,
            field_path,
            args.source_yaml,
            args.out,
            yaw180=args.yaw_180,
            max_rot_deg=args.max_rot_deg,
            drop_labels=tuple(args.drop_label),
            drop_unix=tuple(float(item) for item in args.drop_unix),
        )

    if args.source_yaml is not None:
        extrinsics = load_workcell_extrinsics(str(args.source_yaml))
    else:
        extrinsics = load_workcell_extrinsics()
    _print_banner(field_path, extrinsics.path, args.sd_mm, args.normal_deg)
    if args.print_only:
        return 0

    meta_path = field_path.with_name("fixb_meta.json")
    if not meta_path.is_file():
        meta_path = DEFAULT_META
    runtime = MoldAwareRuntime.from_assets(
        run_type="r1_world_world",
        field_path=field_path,
        meta_path=meta_path,
        dry_run=True,
    )
    runtime.reset()
    if args.record_tcp is not None:
        return record_tcp_session(args, runtime, extrinsics, args.record_tcp)

    csv_path = args.csv
    if csv_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = Path.cwd() / f"mold_calib_{args.mold}_{stamp}.csv"
    csv_path = csv_path.expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()
    print(f"csv: {csv_path}")
    catalog = load_points()
    points = catalog["points"]
    print(
        "Axes: near/far along +X (near is closer to the right-arm base), "
        "left = +Z, right = -Z, crown outward = -Y."
    )
    print(f"{len(points)} touches. Press Enter to record the prompted point. q to finish.\n")
    for i, point in enumerate(points, start=1):
        xyz_mm = expected_xyz(point, args.mold) * 1e3
        print(f"Next {i}/{len(points)}  {point['label']}")
        print(f"  {point['description']}")
        print(f"  expected fixture mm: {_fmt_vec(xyz_mm)}")

    rows: list[dict] = []
    index = 0
    while index < len(points):
        point = points[index]
        try:
            typed = input(f"record {point['label']}> ").strip()
        except EOFError:
            typed = "q"
        if typed.lower() in {"q", "quit", "exit"}:
            break
        tcp6 = read_tcp6_via_rtde(args.rtde_python, args.robot_ip)
        sample = measure_contact(
            runtime, extrinsics.T_fixture_from_right_base, rotvec_to_pose7(tcp6)
        )
        ok = point_passed(
            sample["sd_m"] * 1e3,
            sample["normal_error_deg"],
            args.sd_mm,
            args.normal_deg,
        )
        dist_mm = spot_distance_mm(sample["foot_m"], expected_xyz(point, args.mold))
        warn = dist_mm > catalog["spot_warn_mm"]
        row = row_from_sample(point["label"], sample, ok, dist_mm, warn)
        rows.append(row)
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)
        print_sample(point["label"], row, ok)
        if warn:
            print(
                f"  WARN foot is {dist_mm:.1f} mm from the expected spot "
                f"(limit {catalog['spot_warn_mm']:.0f} mm). Likely the wrong corner."
            )
        index += 1

    missing = [p["label"] for p in points[index:]]
    if missing:
        print("Not recorded: " + ", ".join(missing))
    print_summary(rows, catalog)
    print(f"csv: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
