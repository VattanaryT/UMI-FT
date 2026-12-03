#!/usr/bin/env python3
"""Register the blue bare scan onto tool-tip contact points.

Contact points stay put (fixture-frame TCP from the existing acp zarr, read
only). The scan moves. Initial guesses are identity and a 180 deg flip about
each principal axis of the scan. Does not command the robot.

  python UMIFT_Data/surface_frames_scripts/heldout_blue_register.py
  python UMIFT_Data/surface_frames_scripts/heldout_blue_register.py --self-check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import zarr
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SCAN_PLY = Path("/mnt/data/boeing/scans/blue_tool_bare/merged.ply")
ACP = Path("/mnt/data/umidata/ft/datasets/blue_stringer_evals/acp_replay_buffer.zarr")
OUT = Path("/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/mold_registration")
FORCE_N = 20.0
VOXEL_M = 0.003
MAX_POINTS = 2500


def rot180(axis: np.ndarray) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    return 2.0 * np.outer(a, a) - np.eye(3)


def principal_axes(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return vt


def cloud_from_ply(path: Path, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    pcd = o3d.io.read_point_cloud(str(path))
    pcd = pcd.voxel_down_sample(voxel)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=40))
    pcd.orient_normals_consistent_tangent_plane(20)
    return np.asarray(pcd.points, dtype=np.float64), np.asarray(pcd.normals, dtype=np.float64)


def contact_points(zarr_path: Path, force_n: float) -> dict[str, np.ndarray]:
    root = zarr.open(str(zarr_path), "r")["data"]
    out = {}
    for name in sorted(root.keys(), key=lambda s: int(s.split("_")[-1])):
        ep = root[name]
        pose_t = np.asarray(ep["robot_time_stamps_0"]).reshape(-1)
        pose = np.asarray(ep["ts_pose_fb_0"], dtype=np.float64)
        wrench_t = np.asarray(ep["wrench_time_stamps_0"]).reshape(-1)
        force = np.linalg.norm(np.asarray(ep["wrench_left_0"])[:, :3], axis=1)
        idx = np.clip(np.searchsorted(pose_t, wrench_t), 0, len(pose_t) - 1)
        keep = force >= force_n
        pts = pose[idx[keep], :3]
        if len(pts) > MAX_POINTS:
            pts = pts[np.linspace(0, len(pts) - 1, MAX_POINTS).astype(int)]
        out[name] = pts
    return out


def _plane_step(points, foot, normal) -> tuple[np.ndarray, np.ndarray]:
    rows, rhs = [], []
    for point, target, nrm in zip(points, foot, normal):
        rows.append(np.concatenate([np.cross(point, nrm), nrm]))
        rhs.append(float(np.dot(nrm, target - point)))
    design = np.vstack(rows)
    twist = np.linalg.solve(design.T @ design + 1e-3 * np.eye(6), design.T @ np.asarray(rhs))
    rotvec, trans = twist[:3], twist[3:]
    angle = float(np.linalg.norm(rotvec))
    cap = np.deg2rad(8.0)
    if angle > cap:
        rotvec *= cap / angle
        trans *= cap / angle
    move = float(np.linalg.norm(trans))
    if move > 0.02:
        trans *= 0.02 / move
    return Rotation.from_rotvec(rotvec).as_matrix(), trans


def icp_points_to_cloud(scan, normals, points, iters: int = 40) -> dict:
    """Move `points` onto `scan`. p_on_scan ≈ R @ p + t."""
    tree = cKDTree(scan)
    rot = np.eye(3)
    trans = np.zeros(3)
    current = points.copy()
    prev = None
    for _ in range(iters):
        dist, index = tree.query(current)
        foot = scan[index]
        normal = normals[index]
        rms = float(np.sqrt(np.mean(dist ** 2)))
        if prev is not None and abs(prev - rms) < 1e-6:
            break
        prev = rms
        dR, dv = _plane_step(current, foot, normal)
        current = (dR @ current.T).T + dv
        rot = dR @ rot
        trans = dR @ trans + dv
    dist, _ = tree.query(current)
    return {"R": rot, "t": trans, "rms": float(np.sqrt(np.mean(dist ** 2)))}


def candidate_rots(scan: np.ndarray) -> list[tuple[str, np.ndarray]]:
    axes = principal_axes(scan)
    out = [("identity", np.eye(3))]
    for i, name in enumerate(("pca1", "pca2", "pca3")):
        out.append((f"180_{name}", rot180(axes[i])))
    return out


def place_scan(scan: np.ndarray, rot: np.ndarray, target_center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t with p' = R @ p + t putting the scan centroid on target_center."""
    center = scan.mean(axis=0)
    trans = target_center - rot @ center
    return rot, trans


def compose_scan_transform(rot_s, trans_s, fit: dict) -> np.ndarray:
    """Scan pose in the contact frame. fit moves contacts onto the placed scan."""
    # p_on_scan = Rf @ p_contact + tf, placed = Rs @ p_scan + ts
    # so p_scan_in_contact = Rf.T @ (placed - tf) = Rf.T @ Rs @ p_scan + Rf.T @ (ts - tf)
    placed_R = np.asarray(rot_s)
    placed_t = np.asarray(trans_s)
    T = np.eye(4)
    T[:3, :3] = fit["R"].T @ placed_R
    T[:3, 3] = fit["R"].T @ (placed_t - fit["t"])
    return T


def apply_T(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    return (T[:3, :3] @ points.T).T + T[:3, 3]


def rms_mm(scan, T, points) -> float:
    tree = cKDTree(apply_T(scan, T))
    dist, _ = tree.query(points)
    return float(np.sqrt(np.mean(dist ** 2)) * 1e3)


def pivot_mesh(points: np.ndarray, normals: np.ndarray, voxel: float):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.normals = o3d.utility.Vector3dVector(normals)
    radii = o3d.utility.DoubleVector([2.5 * voxel, 4 * voxel, 6 * voxel])
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, radii)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        raise RuntimeError("ball pivot produced no triangles")
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def register(scan, normals, points) -> list[dict]:
    center = points.mean(axis=0)
    rows = []
    for name, rot in candidate_rots(scan):
        Rs, ts = place_scan(scan, rot, center)
        placed = apply_T(scan, _T(Rs, ts))
        placed_n = (Rs @ normals.T).T
        fit = icp_points_to_cloud(placed, placed_n, points)
        T = compose_scan_transform(Rs, ts, fit)
        rows.append({
            "name": name,
            "rms_mm": rms_mm(scan, T, points),
            "T": T,
        })
    return rows


def _T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def self_check() -> None:
    xs = np.linspace(0, 0.30, 50)
    ys = np.linspace(0, 0.08, 16)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    zz = 0.008 * np.sin(2 * np.pi * xx / 0.15)
    dz = 0.008 * (2 * np.pi / 0.15) * np.cos(2 * np.pi * xx / 0.15)
    normals = np.stack([-dz, np.zeros_like(dz), np.ones_like(dz)], axis=-1).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    scan = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    line = scan[::9]
    truth = _T(rot180(np.array([0.0, 1.0, 0.0])), np.array([0.4, -0.15, 0.1]))
    moved = apply_T(scan, truth)
    moved_n = (truth[:3, :3] @ normals.T).T
    rows = register(moved, moved_n, line)
    best = min(rows, key=lambda row: row["rms_mm"])
    summary = [(r["name"], round(r["rms_mm"], 2)) for r in rows]
    # The sine sheet is symmetric under 180 deg about its width, so two
    # inits match. The other two flips leave the sheet upside down.
    assert best["rms_mm"] < 1.5, summary
    assert max(r["rms_mm"] for r in rows) > 10.0, summary
    print("[self-check] ok", best["name"], summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if (OUT / "T_traj_from_scan.npy").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    scan, normals = cloud_from_ply(SCAN_PLY, VOXEL_M)
    by_ep = contact_points(ACP, FORCE_N)
    pooled = np.concatenate([pts for pts in by_ep.values() if len(pts)])
    print(f"[reg] scan {len(scan)} pts, contact {len(pooled)} at |F|>={FORCE_N:.0f} N")
    rows = register(scan, normals, pooled)
    for row in rows:
        print(f"[reg] {row['name']:12} {row['rms_mm']:7.2f} mm")
    best = min(rows, key=lambda row: row["rms_mm"])
    per_ep = {}
    for name, pts in by_ep.items():
        if len(pts) < 30:
            per_ep[name] = {"dropped": True, "reason": f"{len(pts)} contact points", "n": int(len(pts))}
            print(f"[reg] {name} dropped ({len(pts)} contacts)")
            continue
        per_ep[name] = {
            "dropped": False,
            "n": int(len(pts)),
            "rms_mm": rms_mm(scan, best["T"], pts),
            "T_traj_from_scan": best["T"].tolist(),
        }
        print(f"[reg] {name} n {len(pts)} residual {per_ep[name]['rms_mm']:.2f} mm")
    np.save(OUT / "T_traj_from_scan.npy", best["T"])
    verts, faces = pivot_mesh(scan, normals, VOXEL_M)
    moved = apply_T(verts, best["T"])
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(moved)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    o3d.io.write_triangle_mesh(str(OUT / "mold_in_traj.ply"), mesh)
    report = {
        "scan_ply": str(SCAN_PLY),
        "units": "metres",
        "scan_frame_before": "UR RTDE base (Keyence fusion, point_cloud_builder)",
        "trajectory_frame": "fixture / master-tag TCP",
        "force_threshold_N": FORCE_N,
        "acp_zarr_readonly": str(ACP),
        "candidates_rms_mm": {row["name"]: row["rms_mm"] for row in rows},
        "best": best["name"],
        "best_rms_mm": best["rms_mm"],
        "T_traj_from_scan": best["T"].tolist(),
        "per_episode": per_ep,
    }
    (OUT / "registration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[reg] best {best['name']} {best['rms_mm']:.2f} mm -> {OUT}")


if __name__ == "__main__":
    main()
