#!/usr/bin/env python3
"""Principal curvature of the three layup surfaces, read-only.

Uses the vertices already stored in each runtime ``fixb_field.npz`` (fixture
placement, no transform applied here). The contact patch is the hat the tool
presses: the crown, fillets, and web. The flange plane, the synthetic apron,
and a 10 mm strip inside every free edge are left out.

Curvature is a Gaussian-weighted quadric in the stored tangent frame.
Neighborhood: neighbors inside a 10 mm ball, sigma 5 mm in the tangent plane,
on a 1 mm sample of the mesh. Reported samples are one per 2 mm on the patch.
kappa is 1/mm. Radius is 1/|kappa_max|.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

NEIGHBOR_M = 0.010
SIGMA_M = 0.005
CLOUD_PITCH_M = 0.001
SAMPLE_PITCH_M = 0.002
EDGE_STRIP_M = 0.010
FLAT_NY = 0.90

ROOT = Path("/mnt/data/umidata/ft")
OUT = Path(__file__).resolve().parent / "curvature_contact"
PARTS = (
    (
        "training_stringer",
        ROOT / "mold_aware_datasets/stringer_v3.5_fixb_odom_corr/shared/fixb_field.npz",
    ),
    (
        "blue_held_out",
        ROOT / "held_out_mold/blue_stringer_20261124/field_pca_r020/fixb_field.npz",
    ),
    (
        "curved_thin_stringer",
        ROOT / "held_out_mold/curved_thin_v5/fixb_field.npz",
    ),
)


def boundary_vertices(faces: np.ndarray, n_vert: int) -> np.ndarray:
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edges[key] = edges.get(key, 0) + 1
    mask = np.zeros(n_vert, dtype=bool)
    for (u, v), count in edges.items():
        if count == 1:
            mask[u] = True
            mask[v] = True
    return mask


def voxel_pick(points: np.ndarray, pitch: float) -> np.ndarray:
    key = np.floor(points / pitch).astype(np.int64)
    _, keep = np.unique(key, axis=0, return_index=True)
    return keep


def contact_mask(name: str, data) -> np.ndarray:
    """Hat / web the tool presses. Flange plane and apron are out."""
    vertices = data["vertices"]
    normals = data["normals"]
    apron = np.asarray(data["is_apron"]).astype(bool)
    if "is_wall" in data.files:
        # Curved thin: the field already splits wall from flange and raised cap.
        return np.asarray(data["is_wall"]).astype(bool) & ~apron
    flat = np.abs(normals[:, 1]) > FLAT_NY
    y_flat = vertices[flat & ~apron, 1]
    mid = 0.5 * (float(y_flat.min()) + float(y_flat.max()))
    # +Y is down. The flange is the flat cluster on the table side.
    flange = flat & (vertices[:, 1] > mid)
    return ~apron & ~flange


def principal_curvature(origin, cloud, frame) -> tuple[float, float] | None:
    local = (cloud - origin) @ frame
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    tang = x * x + y * y
    keep = tang <= NEIGHBOR_M * NEIGHBOR_M
    if int(keep.sum()) < 12:
        return None
    x, y, z, tang = x[keep], y[keep], z[keep], tang[keep]
    weight = np.exp(-0.5 * tang / (SIGMA_M * SIGMA_M))
    design = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], axis=1)
    coef, *_ = np.linalg.lstsq(design * weight[:, None], z * weight, rcond=None)
    a, b, c = (float(coef[0]), float(coef[1]), float(coef[2]))
    shape = -np.array([[2.0 * a, b], [b, 2.0 * c]], dtype=np.float64)
    k2, k1 = np.linalg.eigvalsh(shape)
    if not np.isfinite(k1) or not np.isfinite(k2):
        return None
    return float(k1), float(k2)


def measure(name: str, path: Path) -> dict:
    data = np.load(path)
    vertices = data["vertices"].astype(np.float64)
    frames = data["frames"].astype(np.float64)
    on_patch = contact_mask(name, data)
    rim = boundary_vertices(data["faces"], len(vertices))
    distance = np.full(len(vertices), np.inf)
    if rim.any():
        distance, _ = cKDTree(vertices[rim]).query(vertices, k=1)
    # A 10 mm free-edge strip fits the hat. The thin wall is only ~8 mm
    # from edge to edge, so that strip would delete it. Use 1 mm there.
    med_edge = float(np.median(distance[on_patch])) if on_patch.any() else 0.0
    strip = EDGE_STRIP_M if med_edge > 2.0 * EDGE_STRIP_M else 0.001
    on_eval = on_patch & (distance >= strip)
    cloud_ids = voxel_pick(vertices[on_patch], CLOUD_PITCH_M)
    sample_ids = voxel_pick(vertices[on_eval], SAMPLE_PITCH_M)
    sample_xyz = vertices[on_eval][sample_ids]
    nearest = cKDTree(vertices).query(sample_xyz, k=1)[1]
    cloud = vertices[cloud_ids]
    tree = cKDTree(cloud)
    k1 = []
    k2 = []
    kept_xyz = []
    for point, frame_id in zip(sample_xyz, nearest):
        nbrs = tree.query_ball_point(point, NEIGHBOR_M)
        if len(nbrs) < 12:
            continue
        curv = principal_curvature(point, cloud[nbrs], frames[frame_id])
        if curv is None:
            continue
        k1.append(curv[0])
        k2.append(curv[1])
        kept_xyz.append(point)
    k1 = np.asarray(k1, dtype=np.float64)
    k2 = np.asarray(k2, dtype=np.float64)
    xyz = np.asarray(kept_xyz, dtype=np.float64)
    # Stored tensors are 1/m. Report 1/mm.
    k_abs = np.maximum(np.abs(k1), np.abs(k2)) / 1000.0
    return {
        "k1_per_mm": k1 / 1000.0,
        "k2_per_mm": k2 / 1000.0,
        "part": name,
        "field": str(path),
        "n_contact_vertices": int(on_eval.sum()),
        "edge_strip_mm": strip * 1e3,
        "n_samples": int(len(k_abs)),
        "k_abs": k_abs,
        "xyz": xyz,
        "patch_xyz": vertices[on_patch],
        "other_xyz": vertices[~on_patch],
    }


def stats_row(row: dict) -> dict:
    k = row["k_abs"]
    kmin, kmed, kp95 = np.quantile(k, [0.0, 0.5, 0.95])

    def radius(kappa: float) -> float:
        if kappa <= 1e-8:
            return float("inf")
        return 1.0 / float(kappa)

    return {
        "part": row["part"],
        "n_contact_vertices": row["n_contact_vertices"],
        "n_samples": row["n_samples"],
        "neighborhood_mm": NEIGHBOR_M * 1e3,
        "sigma_mm": SIGMA_M * 1e3,
        "edge_strip_mm": row["edge_strip_mm"],
        "abs_kmax_min_per_mm": kmin,
        "abs_kmax_median_per_mm": kmed,
        "abs_kmax_p95_per_mm": kp95,
        "radius_at_min_k_mm": radius(kmin),
        "radius_at_median_k_mm": radius(kmed),
        "radius_at_p95_k_mm": radius(kp95),
    }


def write_csv(rows: list[dict], path: Path) -> None:
    keys = list(rows[0].keys())
    lines = [",".join(keys)]
    for row in rows:
        cells = []
        for key in keys:
            value = row[key]
            if isinstance(value, float):
                cells.append(f"{value:.6g}")
            else:
                cells.append(str(value))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n")


def heatmap(row: dict, path: Path) -> None:
    xyz = row["xyz"]
    pad = 20.0
    xlim = (xyz[:, 0].min() * 1e3 - pad, xyz[:, 0].max() * 1e3 + pad)
    ylim = (xyz[:, 2].min() * 1e3 - pad, xyz[:, 2].max() * 1e3 + pad)
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=140)
    other = row["other_xyz"]
    if len(other):
        keep = (
            (other[:, 0] * 1e3 >= xlim[0])
            & (other[:, 0] * 1e3 <= xlim[1])
            & (other[:, 2] * 1e3 >= ylim[0])
            & (other[:, 2] * 1e3 <= ylim[1])
        )
        shown = other[keep]
        step = max(1, len(shown) // 6000)
        ax.scatter(
            shown[::step, 0] * 1e3,
            shown[::step, 2] * 1e3,
            s=3,
            c="#d0d0d0",
            linewidths=0,
            rasterized=True,
        )
    vmax = max(float(np.quantile(row["k_abs"], 0.95)), 1e-4)
    color = ax.scatter(
        xyz[:, 0] * 1e3,
        xyz[:, 2] * 1e3,
        c=row["k_abs"],
        s=11,
        cmap="inferno",
        vmin=0.0,
        vmax=vmax,
        linewidths=0,
        rasterized=True,
    )
    bar = fig.colorbar(color, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("|κ_max| (1/mm)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("+X (mm)")
    ax.set_ylabel("+Z (mm)")
    ax.set_title(f"{row['part']}  |κ_max|  10 mm quadric")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    measured = [measure(name, path) for name, path in PARTS]
    rows = [stats_row(row) for row in measured]
    write_csv(rows, OUT / "contact_curvature.csv")
    for row in measured:
        heatmap(row, OUT / f"{row['part']}.png")
        summary = stats_row(row)
        print(
            summary["part"],
            "n",
            summary["n_samples"],
            "k",
            f"{summary['abs_kmax_min_per_mm']:.4g}",
            f"{summary['abs_kmax_median_per_mm']:.4g}",
            f"{summary['abs_kmax_p95_per_mm']:.4g}",
            "R",
            f"{summary['radius_at_min_k_mm']:.1f}",
            f"{summary['radius_at_median_k_mm']:.1f}",
            f"{summary['radius_at_p95_k_mm']:.1f}",
            "k1_med",
            f"{float(np.median(row['k1_per_mm'])):.4g}",
            "k2_med",
            f"{float(np.median(row['k2_per_mm'])):.4g}",
        )


if __name__ == "__main__":
    main()
