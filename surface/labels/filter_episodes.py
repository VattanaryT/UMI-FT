"""Build a long-dt-shaped mask from the filter_episodes thresholds.

Rules, on the robot-rate grid:
  dt        timestamp gap above dt_gap_s (the late sample)
  far       in contact and |signed distance| above far_m
  jump      TCP step above pose_jump_m
  neg       whole episode if F·n is negative on more than neg_force_frac of contact
  median    whole episode if the contact signed-distance median is outside ±signed_median_mm

Contact is |F| above contact_force_n. Signed distance is positive outside the mold.
F and n are in the fixture frame. The npz keys match long_dt_gt_100ms_v4.npz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml


def load_thresholds(path: str | Path) -> dict:
    raw = yaml.safe_load(Path(path).read_text())
    need = (
        "dt_gap_s",
        "contact_force_n",
        "far_m",
        "pose_jump_m",
        "neg_force_frac",
        "signed_median_mm",
    )
    missing = [key for key in need if key not in raw]
    if missing:
        raise SystemExit(f"thresholds missing {missing}")
    return raw


def flag_dt(times: np.ndarray, gap_s: float) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    dt = np.diff(times, prepend=times[0])
    return dt > float(gap_s)


def flag_jump(pos: np.ndarray, jump_m: float) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    flag = np.zeros(len(pos), dtype=bool)
    flag[1:] = step > float(jump_m)
    return flag


def flag_far(sd: np.ndarray, force: np.ndarray, contact_n: float, far_m: float) -> np.ndarray:
    contact = np.asarray(force, dtype=np.float64).reshape(-1) > float(contact_n)
    return contact & (np.abs(np.asarray(sd, dtype=np.float64).reshape(-1)) > float(far_m))


def episode_reject(sd, force, dot, contact_n: float, neg_frac: float, median_mm: float):
    """Return (reject_neg, reject_median, median_m, neg_fraction)."""
    contact = np.asarray(force, dtype=np.float64).reshape(-1) > float(contact_n)
    if not np.any(contact):
        return False, False, float("nan"), float("nan")
    sd_c = np.asarray(sd, dtype=np.float64).reshape(-1)[contact]
    neg = float(np.mean(np.asarray(dot, dtype=np.float64).reshape(-1)[contact] < 0.0))
    med = float(np.median(sd_c))
    return neg > float(neg_frac), abs(med) * 1000.0 > float(median_mm), med, neg


def _on_robot(values: np.ndarray, src_t: np.ndarray, robot_t: np.ndarray) -> np.ndarray:
    src_t = np.asarray(src_t, dtype=np.float64).reshape(-1)
    robot_t = np.asarray(robot_t, dtype=np.float64).reshape(-1)
    idx = np.minimum(np.searchsorted(src_t, robot_t), len(src_t) - 1)
    return np.asarray(values)[idx]


def _spans(times: np.ndarray, mask: np.ndarray, gap_s: float = 0.15):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    splits = np.where(np.diff(times[idx]) > gap_s)[0]
    bounds = np.concatenate([[0], splits + 1, [len(idx)]])
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sl = idx[a:b]
        out.append((float(times[sl[0]]), float(times[sl[-1]]), int(len(sl))))
    return out


def scan_episode(group, thresholds: dict) -> dict:
    from surface.labels.fixb_labels import pose7_to_Rp

    robot_t = np.asarray(group["robot_time_stamps_0"], dtype=np.float64).reshape(-1)
    pose = np.asarray(group["ts_pose_fb_0"], dtype=np.float64)
    sd = np.asarray(group["mold_signed_distance_0"], dtype=np.float64).reshape(-1)
    normal = np.asarray(group["mold_normal_0"], dtype=np.float64).reshape(-1, 3)
    wrench = np.asarray(group["wrench_left_0"], dtype=np.float64)
    wrench_t = np.asarray(group["wrench_time_stamps_0"], dtype=np.float64)
    aligned = _on_robot(wrench, wrench_t, robot_t)
    force = np.linalg.norm(aligned[:, :3], axis=1)
    R, _p = pose7_to_Rp(pose)
    world = np.einsum("nij,nj->ni", R, aligned[:, :3])
    dot = np.sum(world * normal, axis=1)
    dt = flag_dt(robot_t, thresholds["dt_gap_s"])
    far = flag_far(sd, force, thresholds["contact_force_n"], thresholds["far_m"])
    jump = flag_jump(pose[:, :3], thresholds["pose_jump_m"])
    neg, med_bad, med, neg_frac = episode_reject(
        sd,
        force,
        dot,
        thresholds["contact_force_n"],
        thresholds["neg_force_frac"],
        thresholds["signed_median_mm"],
    )
    sample = dt | far | jump
    if neg or med_bad:
        sample = np.ones(len(robot_t), dtype=bool)
    return {
        "flag": sample,
        "dt": dt,
        "far": far,
        "jump": jump,
        "neg": neg,
        "median_bad": med_bad,
        "median_m": med,
        "neg_frac": neg_frac,
        "times": robot_t,
        "n": int(len(robot_t)),
    }


def collect(zarr_path: str, thresholds: dict, max_episode: int | None):
    import zarr

    root = zarr.open(zarr_path, "r")["data"]
    rows = []
    for key in sorted(root.keys(), key=lambda name: int(name.split("_")[-1])):
        if not key.startswith("episode_"):
            continue
        ep = int(key.split("_")[-1])
        if max_episode is not None and ep > int(max_episode):
            continue
        row = scan_episode(root[key], thresholds)
        row["episode"] = ep
        rows.append(row)
    return rows


def save_mask(path: Path, rows: list[dict], gap_s: float) -> None:
    path = Path(path)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    indices = []
    dts = []
    for row in rows:
        hit = np.flatnonzero(row["flag"])
        times = row["times"]
        dt = np.diff(times, prepend=times[0])
        for i in hit:
            episodes.append(row["episode"])
            indices.append(int(i))
            dts.append(float(dt[i]))
    np.savez(
        path,
        threshold_s=np.float64(gap_s),
        flagged_episode=np.asarray(episodes, dtype=np.int64),
        flagged_index=np.asarray(indices, dtype=np.int64),
        flagged_dt_s=np.asarray(dts, dtype=np.float64),
    )


def report(rows: list[dict]) -> str:
    n = sum(row["n"] for row in rows)
    flagged = sum(int(row["flag"].sum()) for row in rows)
    lines = []
    excluded = []
    spanned = []
    for row in rows:
        ep = row["episode"]
        if row["neg"] or row["median_bad"]:
            why = []
            if row["neg"]:
                why.append(f"F·n<0 {row['neg_frac']:.0%}")
            if row["median_bad"]:
                why.append(f"median {row['median_m'] * 1000:.1f} mm")
            excluded.append(f"{ep} ({', '.join(why)})")
            continue
        n_dt = int(row["dt"].sum())
        n_far = int(row["far"].sum())
        n_jump = int(row["jump"].sum())
        if n_dt or n_far or n_jump:
            rec = row["times"] - 5.0
            bits = []
            for name, mask in (("far", row["far"]), ("jump", row["jump"]), ("dt", row["dt"])):
                spans = _spans(rec, mask)
                if spans:
                    shown = ", ".join(f"{a:.1f}-{b:.1f}s" for a, b, _n in spans[:6])
                    bits.append(f"{name} {shown}")
            spanned.append(f"{ep} dt {n_dt} far {n_far} jump {n_jump} {'; '.join(bits)}")
    lines.append("excluded: " + (", ".join(excluded) if excluded else "none"))
    lines.append("spans:")
    lines.extend(f"  {line}" for line in spanned) if spanned else lines.append("  none")
    lines.append(f"samples {flagged}/{n} = {100.0 * flagged / max(n, 1):.2f}%")
    return "\n".join(lines)


def _self_check() -> None:
    t = np.array([0.0, 0.005, 0.2])
    assert list(flag_dt(t, 0.1)) == [False, False, True]
    pos = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.08, 0, 0]])
    assert list(flag_jump(pos, 0.05)) == [False, False, True]
    sd = np.array([0.0, 0.2, 0.2])
    force = np.array([10.0, 10.0, 1.0])
    assert list(flag_far(sd, force, 5.0, 0.1)) == [False, True, False]
    neg, med_bad, _med, frac = episode_reject(
        np.array([0.0, 0.0, 0.02]),
        np.array([10.0, 10.0, 1.0]),
        np.array([-1.0, -1.0, 1.0]),
        5.0,
        0.30,
        8.0,
    )
    assert neg and frac == 1.0 and not med_bad
    _neg, med_bad, med, _frac = episode_reject(
        np.array([0.02, 0.02]),
        np.array([10.0, 10.0]),
        np.array([1.0, 1.0]),
        5.0,
        0.30,
        8.0,
    )
    assert med_bad and abs(med - 0.02) < 1e-12


def main(argv: list[str] | None = None) -> int:
    _self_check()
    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--out")
    parser.add_argument("--max-episode", type=int)
    args = parser.parse_args(argv)
    thresholds = load_thresholds(args.thresholds)
    rows = collect(args.zarr, thresholds, args.max_episode)
    print(report(rows))
    if args.out:
        save_mask(Path(args.out), rows, float(thresholds["dt_gap_s"]))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
