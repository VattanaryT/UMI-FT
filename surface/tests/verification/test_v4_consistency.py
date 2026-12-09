"""Sampled checks that each dataset sits on its own field.

Does not load rgb or depth. Robot-rate arrays are read at STRIDE except the
three held-out episodes, which are rebuilt in full.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

SCRIPTS = Path(__file__).resolve().parents[3] / "surface"
sys.path.insert(0, str(SCRIPTS))

from diffusion_policy.common.sampler_umift import get_val_mask  # noqa: E402
from surface.labels.filter_episodes import load_thresholds, scan_episode  # noqa: E402
from surface.labels.fixb_labels import pose7_to_Rp  # noqa: E402
from PyriteUtility.data_pipeline.wrench_baseline_utils import (  # noqa: E402
    time_based_moving_average,
)
from PyriteUtility.planning_control.compliance_helpers import (  # noqa: E402
    VirtualTargetEstimator,
)

pytestmark = pytest.mark.slow

STRIDE = 20
CONTACT_N = 5.0
REPORT_MM = 3.0
THRESHOLDS = SCRIPTS / "configs" / "filter_episodes.yaml"
V4_LEVER = (-0.01, -0.172, -0.1454)
V35_LEVER = (-0.01, -0.157, -0.136)
DATA = Path("/mnt/data/umidata/ft")


def _names(group) -> list[str]:
    return sorted(
        (key for key in group.keys() if str(key).startswith("episode_")),
        key=lambda key: int(str(key).split("_")[-1]),
    )


def _lever(path: Path) -> list[float]:
    info = json.loads(zarr.open(str(path), "r").attrs["conversion_info"])
    return [float(x) for x in info["p_t265_in_tcp_m"]]


def _sessions(folder: Path) -> list[str]:
    return sorted(path.name.replace("_ee_master.npz", "") for path in folder.glob("*_ee_master.npz"))


def _stiffness(wrench, wrench_t, robot_t) -> np.ndarray:
    smoothed = time_based_moving_average(np.asarray(wrench), np.asarray(wrench_t).reshape(-1), 1.0)
    robot_t = np.asarray(robot_t, dtype=np.float64).reshape(-1)
    index = np.minimum(np.searchsorted(np.asarray(wrench_t).reshape(-1), robot_t), len(smoothed) - 1)
    estimator = VirtualTargetEstimator(3000, 200, 2.0, 8, 3, 0.02)
    stiffness, _offset = estimator.batch_update(smoothed[index])
    return np.squeeze(stiffness)


def _episode_sample(group) -> dict:
    pose = np.asarray(group["ts_pose_fb_0"])
    wrench = np.asarray(group["wrench_left_0"])
    wrench_t = np.asarray(group["wrench_time_stamps_0"]).reshape(-1)
    robot_t = np.asarray(group["robot_time_stamps_0"]).reshape(-1)
    index = np.minimum(np.searchsorted(wrench_t, robot_t), len(wrench) - 1)
    force = np.linalg.norm(wrench[index, :3], axis=1)
    step = np.arange(0, len(pose), STRIDE)
    _rotation, position = pose7_to_Rp(pose[step])
    contact = force[step] > CONTACT_N
    speed = np.linalg.norm(np.diff(position, axis=0), axis=1) / np.maximum(np.diff(robot_t[step]), 1e-6)
    return {
        "duration_s": float(robot_t[-1] - robot_t[0]),
        "speed_m_s": float(np.median(speed)) if len(speed) else float("nan"),
        "contact_force_n": float(np.median(force[step][contact])) if np.any(contact) else float("nan"),
        "contact_frac": float(np.mean(contact)),
    }


def _gate_episode(group, thresholds) -> dict:
    """Signed median and F·n on contact samples the mask keeps."""
    row = scan_episode(group, thresholds)
    if row["neg"] or row["median_bad"]:
        why = []
        if row["neg"]:
            why.append(f"F·n<0 {row['neg_frac']:.0%}")
        if row["median_bad"]:
            why.append(f"median {row['median_m'] * 1e3:.1f} mm")
        return {"status": "excluded", "why": ", ".join(why)}
    sd = np.asarray(group["mold_signed_distance_0"], dtype=np.float64).reshape(-1)
    normal = np.asarray(group["mold_normal_0"], dtype=np.float64).reshape(-1, 3)
    wrench = np.asarray(group["wrench_left_0"])
    wrench_t = np.asarray(group["wrench_time_stamps_0"]).reshape(-1)
    robot_t = np.asarray(group["robot_time_stamps_0"]).reshape(-1)
    index = np.minimum(np.searchsorted(wrench_t, robot_t), len(wrench) - 1)
    aligned = wrench[index]
    keep = (np.linalg.norm(aligned[:, :3], axis=1) > CONTACT_N) & ~row["flag"]
    if not np.any(keep):
        return {"status": "fail", "why": "no contact samples after the mask"}
    median_mm = float(np.median(sd[keep]) * 1e3)
    rotation, _position = pose7_to_Rp(np.asarray(group["ts_pose_fb_0"])[keep])
    dot = np.sum(np.einsum("nij,nj->ni", rotation, aligned[keep, :3]) * normal[keep], axis=1)
    neg_frac = float(np.mean(dot < 0.0))
    limit_mm = float(thresholds["signed_median_mm"])
    reasons = []
    if abs(median_mm) > limit_mm:
        reasons.append(f"signed median {median_mm:+.2f} mm")
    if neg_frac > float(thresholds["neg_force_frac"]):
        reasons.append(f"F·n<0 {neg_frac:.0%}")
    return {
        "status": "fail" if reasons else "pass",
        "why": "; ".join(reasons),
        "median_mm": median_mm,
        "neg_frac": neg_frac,
        "within_3": abs(median_mm) <= REPORT_MM,
    }


def _check_dataset(spec) -> dict:
    assert np.allclose(_lever(spec["zarr"]), spec["lever"], atol=1e-6)
    os.environ["UMIFT_MOLD_FIELD"] = str(spec["field"])
    import surface.backends.hardware.r1rel_local as r1rel_local

    r1rel_local._field = None
    r1rel_local._smooth_table = None
    source = zarr.open(str(spec["zarr"]), "r")["data"]
    labels = zarr.open(str(spec["labels"]), "r")["data"]
    names = _names(labels)[: spec["episodes"]]
    thresholds = load_thresholds(THRESHOLDS)
    failures = []
    counts = {"pass": 0, "fail": 0, "excluded": 0, "within_3": 0}
    stats = []
    for name in names:
        stats.append(_episode_sample(source[name]))
        gate = _gate_episode(labels[name], thresholds)
        counts[gate["status"]] += 1
        if gate.get("within_3"):
            counts["within_3"] += 1
        if gate["status"] == "fail":
            failures.append(f"{spec['name']} {name} {gate['why']}")
    held = [name for name, flag in zip(_names(labels), get_val_mask(len(_names(labels)), 0.1, seed=42)) if flag][:3]
    rebuild = []
    for name in held:
        group = labels[name]
        tool, position = pose7_to_Rp(np.asarray(group["ts_pose_fb_0"]))
        times = np.asarray(group["robot_time_stamps_0"], dtype=np.float64).reshape(-1)
        rgb = np.asarray(group["rgb_time_stamps_0"])
        follow, _frames, _feet, _anchors = r1rel_local.choose_follow(position, times, rgb, tool[0], None)
        stored = np.asarray(group["mold_R_follow_0"], dtype=np.float32)
        stiffness = _stiffness(
            np.asarray(group["wrench_left_0"]),
            group["wrench_time_stamps_0"],
            times,
        )
        rebuild.append(
            (
                name,
                float(np.max(np.abs(follow.astype(np.float32) - stored))),
                float(np.max(np.abs(stiffness - np.asarray(group["stiffness_0"]).reshape(-1)))),
            )
        )
    return {
        "failures": failures,
        "counts": counts,
        "stats": stats,
        "rebuild": rebuild,
        "sessions": _sessions(spec["sessions"]),
    }


def _mean(rows, key) -> float:
    values = [row[key] for row in rows if np.isfinite(row[key])]
    return float(np.mean(values)) if values else float("nan")


def test_v4_and_v35_match_their_fields():
    specs = [
        {
            "name": "stringer_v4",
            "zarr": DATA / "datasets/stringer_v4/acp_replay_buffer.zarr",
            "labels": DATA / "mold_aware_datasets/stringer_v4_fixb/r1rel_local_v2_anchor/acp_replay_buffer.zarr",
            "field": DATA / "mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz",
            "sessions": DATA / "datasets/stringer_v4/tag_traj",
            "lever": V4_LEVER,
            "episodes": 57,
        },
        {
            "name": "stringer_v3.5",
            "zarr": DATA / "datasets/stringer_v3.5/acp_replay_buffer.zarr",
            "labels": DATA / "mold_aware_datasets/stringer_v3.5_fixb_odom_corr/r1rel_local_v2_anchor/acp_replay_buffer.zarr",
            "field": DATA / "mold_aware_datasets/stringer_v3.5_fixb_odom_corr/shared/fixb_field.npz",
            "sessions": DATA / "datasets/stringer_v3.5/tag_traj",
            "lever": V35_LEVER,
            "episodes": 50,
        },
    ]
    reports = [_check_dataset(spec) for spec in specs]
    for spec, report in zip(specs, reports):
        counts = report["counts"]
        print(
            f"\n[{spec['name']}] sessions {len(report['sessions'])} "
            f"gate pass {counts['pass']} fail {counts['fail']} excluded {counts['excluded']} "
            f"of {counts['pass'] + counts['fail'] + counts['excluded']}; "
            f"within ±3 mm {counts['within_3']}"
        )
        if spec["name"] == "stringer_v3.5":
            print(f"  r1rel subset is the first 50 ({report['sessions'][49]} and earlier)")
        for name, follow_err, stiff_err in report["rebuild"]:
            print(f"  rebuild {name} follow max {follow_err:.3g} stiffness max {stiff_err:.3g}")
    keys = ("duration_s", "speed_m_s", "contact_force_n", "contact_frac")
    left, right = reports
    for key in keys:
        a, b = _mean(left["stats"], key), _mean(right["stats"], key)
        rel = abs(a - b) / max(abs(b), 1e-9)
        flag = " FLAG" if rel > 0.20 else ""
        print(f"[stats] {key} v4 {a:.4g} v35 {b:.4g} rel {rel:.2%}{flag}")
    failures = left["failures"] + right["failures"]
    assert not failures, "signed median / F·n:\n" + "\n".join(failures)
    for report in reports:
        assert sum(report["counts"].values()) > 0
        for _name, follow_err, stiff_err in report["rebuild"]:
            assert follow_err < 1e-5
            assert stiff_err < 1e-3
