#!/usr/bin/env python3
"""Check that live.py reproduces the training depth_0 frames when given the training disparity and
starting pose (global correction x tag pose). Runs in the `ffs` env on a dataset that has
disp_cache, align.zarr and policy_inputs (e.g. stringer_v4).

    ~/miniforge3/envs/ffs/bin/python check_live_equivalence.py <acp episode index> [n frames]

Expect img_exact == frames. Frames where the training fallback ran are skipped: live seeds the
fallback from the past only.
"""
import sys, glob, time, json
from pathlib import Path
import numpy as np, zarr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live as L
C = L.C
idx = int(sys.argv[1]); nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 60
ds = "stringer_v4"
ep = C.EpisodeData(ds, idx)
PI = Path("/mnt/data/umidata/ft/ffs_depth_proto/policy_inputs") / ds
npz = np.load(PI / f"ep{idx:03d}_{ep.stem}.npz")
loo = np.load(PI / "baseline_loo.npz")
az = zarr.open(str(C.PROTO / "defects/A" / ds / f"ep{idx:03d}_{ep.stem}" / "align.zarr"), "r")
G = np.array(az.attrs["G_tukey"]); fb = np.asarray(az["fallback"][:]); fitf = np.asarray(az["fit_final"][:])
la = L.LiveA(PI / "baseline_all.npz", ep.fx, ep.fx, C.fe.IR_CX, C.fe.IR_CY, ep.fB, ep.tool_mask,
             B_mold_mm=loo["B_mold_loo_mm"][idx])
frames = npz["frame"]
sel = [k for k in range(len(frames)) if fb[frames[k]] == 0][:: max(1, len(frames)//nmax)][:nmax]
res = dict(n=0, fit_absdiff=[], ok_agree=0, defect_maxdiff=[], defect_nan_mismatch=0, depth_maxdiff=[], img_exact=0, t=[])
for k in sel:
    f = int(frames[k])
    out = la.process(ep.disp[f], G @ ep.tag_pose(f))
    res["n"] += 1
    res["t"].append(out["t_total_s"])
    res["fit_absdiff"].append(abs(out["fit"] - float(npz["fit"][k])))
    res["ok_agree"] += int(out["ok"] == bool(npz["frame_ok"][k]))
    a, b = out["defect_mm"].astype(np.float32), npz["defect_mm"][k].astype(np.float32)
    res["defect_nan_mismatch"] += int((np.isnan(a) != np.isnan(b)).sum())
    m = np.isfinite(a) & np.isfinite(b)
    res["defect_maxdiff"].append(float(np.abs(a[m] - b[m]).max()) if m.any() else 0.0)
    da, dbb = out["ffs_depth_m"].astype(np.float32), npz["ffs_depth_m"][k].astype(np.float32)
    mm = np.isfinite(da) & np.isfinite(dbb)
    res["depth_maxdiff"].append(float(np.abs(da[mm]-dbb[mm]).max()) + float((np.isnan(da)!=np.isnan(dbb)).sum()))
    ref = L.encode(npz["ffs_depth_m"][k], npz["defect_mm"][k], bool(npz["frame_ok"][k]))
    ex = np.array_equal(ref, out["img"])
    res["img_exact"] += int(ex)
    res.setdefault("nonexact_live_fallback", []).append(bool(out["fallback"])) if not ex else None
print(json.dumps(dict(episode=idx, frames=res["n"], ok_agree=res["ok_agree"], img_exact=res["img_exact"],
      fit_absdiff_max=max(res["fit_absdiff"]), defect_maxdiff_max=max(res["defect_maxdiff"]),
      defect_nan_mismatch=res["defect_nan_mismatch"], depth_diff_max=max(res["depth_maxdiff"]),
      t_ms_median=1000*float(np.median(res["t"])), t_ms_p95=1000*float(np.percentile(res["t"],95)),
      fallback_frames_in_training=int(fb[frames].sum()), nonexact_live_fallback=res.get("nonexact_live_fallback", []))))
