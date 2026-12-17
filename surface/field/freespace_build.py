"""Build a free-space orientation grid with the existing Laplace solver.

Does not edit ``build_diffused_field``. New npz only, under a path that is
not an existing field directory.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

CELL = 0.004
PAD = 0.16
BAND = 0.14


def _refuse(out: Path) -> None:
    text = str(out).replace("\\", "/")
    if "mold_aware_datasets" in text or "/sim/fields/" in text:
        raise ValueError(f"refusing to write into an existing field directory: {out}")
    if out.exists():
        raise FileExistsError(out)


def build_volume(mesh_npz, out_npz, cell: float = CELL, pad: float = PAD, band: float = BAND, frames_npz=None) -> Path:
    """Dirichlet boundary from the mesh field, harmonic fill out to ``band`` meters."""
    out = Path(out_npz)
    _refuse(out)
    from surface.field.fixb_diffused_field import build_diffused_field
    from surface.field.fixb_field import FixBMoldField
    from surface.field.fixb_smooth_field import SmoothFrameField

    if frames_npz:
        field = SmoothFrameField(Path(mesh_npz), Path(frames_npz))
        frames = np.asarray(field._ori, dtype=np.float32)
    else:
        field = FixBMoldField(Path(mesh_npz))
        frames = np.asarray(field.frames, dtype=np.float32)
    diffused = build_diffused_field(field, cell=float(cell), pad=float(pad), band=float(band))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    if tmp.exists():
        tmp.unlink()
    np.savez(
        tmp,
        grid=np.asarray(diffused.grid, dtype=np.float32),
        origin=np.asarray(diffused.origin, dtype=np.float64),
        cell=np.float64(diffused.cell),
        frames=frames,
        pad=np.float64(pad),
        band=np.float64(band),
    )
    os.replace(tmp, out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--frames", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cell", type=float, default=CELL)
    parser.add_argument("--pad", type=float, default=PAD)
    parser.add_argument("--band", type=float, default=BAND)
    args = parser.parse_args(argv)
    path = build_volume(args.mesh, args.out, cell=args.cell, pad=args.pad, band=args.band, frames_npz=args.frames)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
