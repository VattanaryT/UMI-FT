"""Approach A, one frame at a time: FFS disparity + camera pose -> the policy's depth_0 frame.

This is the live (inference) version of the offline pipeline that built the ffsA training data:
  run_ffs_disp.py   FFS disparity, kept at pixel stride 2 and stored as float16
  align_episode.py  per-frame annealed-Tukey alignment to the mold (align_standard), then the
                    multi-start fallback (align_fallback) when the fit gate fails
  policy_inputs.py  defect = resid - B_mold[cell]; frame_ok = fit >= MIN_FIT; FFS depth (tool NOT masked)
  build_policy_dataset.encode   -> (224,224,3) float16

It calls the same functions (core.py, build_policy_dataset.encode). It also applies the same
float16 rounding of disparity, defect and depth. Only two things differ from training, and both
are inherent to running live:
  - Starting pose. Training used the global correction times the tag pose of the handheld wand.
    Live uses the robot kinematics times the hand-eye calibration (see ffsA_obs.py).
  - Fallback seeds. Training seeded the fallback from converged frames up to 45 frames before AND
    after. Live only has the past: the last converged correction.

Import with ``load_live()`` from a process where FFS's own top-level ``core`` package may already
be imported (the FFS model unpickles classes from ``core.*``): defects_A/core.py is loaded under the
name ``ffsA_core`` so the two never collide.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(HERE.parent))  # ffs_episode
C = _load("ffsA_core", HERE / "core.py")
encode = _load("ffsA_build_policy_dataset", HERE.parent / "build_policy_dataset.py").encode
fe = C.fe


def tool_mask_from_disp(disp: np.ndarray, fB: float) -> np.ndarray:
    """Static scraper pixels from a stack of stride-2 disparities (T,240,320): the rule used for
    every training episode (core.EpisodeData / robot_common.RobotEpisode)."""
    import cv2
    dd = disp[:: max(1, len(disp) // 200)].astype(np.float32)
    tm = (np.std(dd, axis=0) < 1.0) & (np.median(dd, axis=0) > fB / 0.17)
    return cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


class LiveA:
    def __init__(self, baseline_npz: str | Path, fx: float, fy: float, cx: float, cy: float, fB: float,
                 tool_mask: np.ndarray, mold_field: str | None = None, seed: int = 0,
                 B_mold_mm: np.ndarray | None = None):
        """baseline_npz: policy_inputs/<dataset>/baseline_all.npz of the dataset the checkpoint was
        trained on. B_mold_mm overrides its baseline (tests: a training episode's leave-one-out one)."""
        b = np.load(baseline_npz, allow_pickle=True)
        if mold_field is None:
            mold_field = str(b["mold_field"]) if "mold_field" in b else fe.DEFAULT_MOLD
        field = mold_field
        self.mold = C.RobustMold(field)
        self.sp = C.SurfaceParam(self.mold, field)
        if tuple(b["grid_shape"]) != tuple(self.sp.shape):
            raise ValueError(f"baseline grid {tuple(b['grid_shape'])} != mold grid {self.sp.shape} ({field})")
        if not np.isclose(float(b["u0_m"]), self.sp.u0) or not np.isclose(float(b["cell_m"]), C.CELL):
            raise ValueError("baseline grid origin/cell does not match the mold field")
        self.B = np.asarray(b["B_mold_mm"] if B_mold_mm is None else B_mold_mm, np.float32).ravel()
        assert self.B.size == self.sp.ns * self.sp.nu
        self.fB = float(fB)
        self.tool_mask = np.asarray(tool_mask, bool)
        assert self.tool_mask.shape == (C.H, C.W), self.tool_mask.shape
        v, uu = np.mgrid[0:C.H, 0:C.W]
        self.rays = np.stack([(uu * fe.DS - cx) / fx, (v * fe.DS - cy) / fy, np.ones_like(uu, float)], -1)
        self.xs = np.arange(0, 640, fe.DS)[None, :]
        self.pert = C.perturbation_seeds()
        self.rng = np.random.default_rng(seed)
        self.D_prev = None  # last correction whose frame passed the gate

    def reset(self):
        """Call at the start of every episode (training had no cross-episode memory)."""
        self.D_prev = None

    # -------------------------------------------------------------- pieces (same as core.EpisodeData)
    def depth(self, disp16: np.ndarray, tool: bool) -> np.ndarray:
        Z = self.fB / np.maximum(disp16.astype(np.float32), 1e-3)
        Z[((self.xs - disp16) < 0) | (Z < fe.ZMIN) | (Z > fe.ZMAX)] = np.nan
        if tool:
            Z[self.tool_mask] = np.nan
        return Z

    def cloud_cam(self, Z):
        ok = np.isfinite(Z).ravel()
        return (self.rays * Z[..., None]).reshape(-1, 3)[ok], np.flatnonzero(ok)

    # -------------------------------------------------------------- one frame
    def process(self, disp: np.ndarray, T_fixture_cam0: np.ndarray) -> dict:
        """disp: (240,320) FFS disparity in px at stride 2 (any float dtype; rounded to float16 like
        the training cache). T_fixture_cam0: starting camera pose in the fixture frame.
        Returns img (224,224,3) float16 depth_0 frame, plus fit, ok, the per-pixel maps and timings."""
        t0 = time.perf_counter()
        disp16 = np.asarray(disp).astype(np.float16)
        Pc, pix = self.cloud_cam(self.depth(disp16, tool=True))
        defect = np.full(C.H * C.W, np.nan, np.float32)
        fit, fallback, D = 0.0, False, np.eye(4)
        if len(Pc) >= 500:
            Pw = C.xf(Pc, T_fixture_cam0)
            D = C.align_standard(Pw, self.mold, "tukey")
            fit = self.mold.frac_close(Pw, D)
            if fit < C.MIN_FIT:
                c = Pw.mean(0)
                seeds = [np.eye(4), D] + ([self.D_prev] if self.D_prev is not None else [])
                seeds += [C._about(S, c) for S in self.pert]
                D2, _ = C.align_fallback(Pw, self.mold, seeds, self.rng)
                f2 = self.mold.frac_close(Pw, D2)
                if f2 > fit:
                    D, fit, fallback = D2, f2, True
            if fit >= C.MIN_FIT:
                self.D_prev = D
            sd, cp, _, apr = self.mold.closest(C.xf(Pc, D @ T_fixture_cam0))
            on = (np.abs(sd) < fe.ON_MOLD_MM / 1000) & ~apr
            cc = np.where(on, self.sp.cells(cp), -1)
            b = np.where(cc >= 0, self.B[np.maximum(cc, 0)], np.nan)
            # align_episode.py writes sd*1000 into a float32 map, stores it as float16 (align.zarr);
            # policy_inputs.py subtracts the baseline in float32 and rounds to float16 again.
            r16 = (sd * 1000).astype(np.float32).astype(np.float16).astype(np.float32)
            defect[pix] = r16 - b
        t1 = time.perf_counter()
        ok = bool(np.nan_to_num(fit, nan=0.0) >= C.MIN_FIT)
        defect16 = defect.reshape(C.H, C.W).astype(np.float16)
        depth16 = self.depth(disp16, tool=False).astype(np.float16)
        img = encode(depth16, defect16, ok)
        return dict(img=img, fit=float(fit), ok=ok, fallback=fallback, D=D, defect_mm=defect16,
                    ffs_depth_m=depth16, n_pts=int(len(Pc)), t_align_s=t1 - t0, t_total_s=time.perf_counter() - t0)
