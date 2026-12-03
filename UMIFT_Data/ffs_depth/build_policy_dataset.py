#!/usr/bin/env python3
"""Copy an acp_replay_buffer.zarr and replace depth_0 with FFS depth + approach-A defect residual.

Per-episode inputs come from defects_A (``policy_inputs/<dataset>/ep<NNN>_<stem>.npz``): FFS depth and
the A defect map (resid - leave-one-out B_mold - B_cam, mm, + = above the bare mold), on the IR1 image
grid at 240x320, computed on every 3rd camera frame (5 fps).

depth_0 keeps its existing format, so no model, config or sampler change is needed: (T, 224, 224, 3)
float16 "meters" in [0, depth_clip=0.5]. The policy divides by the clip, so each channel reaches the
encoder as 0..1:
  ch0  FFS depth [m], clipped to 0.5; 0 = invalid (same meaning as the native depth it replaces)
  ch1  defect: 0.25 + clip(defect_mm, -DEFECT_RANGE_MM, +DEFECT_RANGE_MM) * 0.25 / DEFECT_RANGE_MM
       (0 mm -> 0.25 = mid grey; invalid -> 0.25)
  ch2  valid: 0.5 where the defect value is valid and the frame passed A's fit gate, else 0
Resize 320x240 -> 224x224 with INTER_NEAREST and no letterbox. That is what the converter and the
live runner do for depth_0, so the depth image stays aligned with how depth was always fed.
Frames between computed ones repeat the latest computed frame (zero-order hold), which is what a
5 fps live pipeline delivers. The start pad repeats frame 0, the same as the converter does for every
stream.

    ~/miniforge3/envs/pyrite/bin/python UMIFT_Data/ffs_depth/build_policy_dataset.py \
        --src /mnt/data/umidata/ft/datasets/stringer_v3.5_base \
        --inputs /mnt/data/umidata/ft/ffs_depth_proto/policy_inputs/stringer_v3.5_base \
        --dst /mnt/data/umidata/ft/datasets/stringer_v3.5_base_ffsA
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import zarr

DEPTH_CLIP = 0.5
DEFECT_RANGE_MM = 8.0


def encode(ffs_m: np.ndarray, defect_mm: np.ndarray, ok: bool) -> np.ndarray:
    """(240,320) maps -> (224,224,3) float16 depth_0 frame."""
    d = np.nan_to_num(ffs_m.astype(np.float32), nan=0.0)
    d = np.clip(d, 0.0, DEPTH_CLIP)
    r = defect_mm.astype(np.float32)
    valid = np.isfinite(r) & bool(ok)
    rc = 0.25 + np.clip(np.nan_to_num(r, nan=0.0), -DEFECT_RANGE_MM, DEFECT_RANGE_MM) * (0.25 / DEFECT_RANGE_MM)
    rc[~valid] = 0.25
    img = np.stack([d, rc, valid.astype(np.float32) * DEPTH_CLIP], -1)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_NEAREST)
    return np.clip(img, 0.0, DEPTH_CLIP).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    src_z, dst_z = a.src / "acp_replay_buffer.zarr", a.dst / "acp_replay_buffer.zarr"
    if dst_z.exists():
        if not a.overwrite:
            raise SystemExit(f"{dst_z} exists (use --overwrite)")
        shutil.rmtree(dst_z)
    a.dst.mkdir(parents=True, exist_ok=True)
    print(f"copying {src_z} -> {dst_z}", flush=True)
    shutil.copytree(src_z, dst_z)
    unified = sorted(glob.glob(str(a.src / "zarr" / "*_unified.zarr")))
    root = zarr.open(str(dst_z), "r+")
    data = root["data"]
    n_eps = len(data.keys())
    assert n_eps == len(unified), (n_eps, len(unified))
    summary = []
    for i in range(n_eps):
        stem = Path(unified[i]).name.replace("_unified.zarr", "")
        f = a.inputs / f"ep{i:03d}_{stem}.npz"
        if not f.is_file():
            raise SystemExit(f"missing policy input {f}")
        z = np.load(f)
        frames, ok = z["frame"].astype(int), z["frame_ok"].astype(bool)
        ep = data[f"episode_{i}"]
        T_acp = ep["depth_0"].shape[0]
        T_cam = zarr.open(unified[i], "r")["camera/color/timestamp_sec_unified"].shape[0]
        pad = T_acp - T_cam
        assert pad >= 0 and frames.max() < T_cam, (i, pad, frames.max(), T_cam)
        enc = np.stack([encode(z["ffs_depth_m"][k], z["defect_mm"][k], ok[k]) for k in range(len(frames))])
        # zero-order hold: camera frame t uses the latest computed frame <= t
        src_idx = np.clip(np.searchsorted(frames, np.arange(T_cam), side="right") - 1, 0, len(frames) - 1)
        out = np.empty((T_acp, 224, 224, 3), np.float16)
        out[:pad] = enc[src_idx[0]]
        out[pad:] = enc[src_idx]
        ep["depth_0"][:] = out
        summary.append(dict(episode=i, stem=stem, frames_computed=int(len(frames)), frame_ok=float(ok.mean()),
                            T_acp=int(T_acp), pad=int(pad)))
        print(f"[ep{i:02d}] {stem}: {len(frames)} computed, ok {ok.mean():.2f}, T {T_acp} (pad {pad})", flush=True)
    info = dict(source=str(src_z), inputs=str(a.inputs), depth_0="ch0 FFS depth m (0=invalid) | ch1 0.25+defect_mm*0.25/"
                f"{DEFECT_RANGE_MM} (+=above mold) | ch2 valid*0.5 ; 320x240->224 INTER_NEAREST ; 5 fps zero-order hold",
                defect_range_mm=DEFECT_RANGE_MM, depth_clip=DEPTH_CLIP, episodes=summary)
    root.attrs["depth_0_ffsA"] = info
    (a.dst / "ffsA_build.json").write_text(json.dumps(info, indent=1))
    print("done", dst_z)


if __name__ == "__main__":
    main()
