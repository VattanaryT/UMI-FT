#!/usr/bin/env python3
"""FFS + approach-A worker for live inference. Runs in the ``ffs`` conda env (torch 2.6 + xformers),
which the ``pyrite`` runner cannot import. The runner side is
PyriteEnvSuites/envs/task/ffsA_obs.py, which starts this script as a child process.

Protocol (stdin -> stdout, binary): each message is <u32 header length><JSON header><payload>.
  request  {"type": "frame", "id", "T_fixture_cam0": 16 floats row-major}  payload = IR1 + IR2 (480x640 uint8 each)
           {"type": "reset"}   new episode: forget the last converged alignment
           {"type": "close"}
  reply    {"type": "result", "id", "fit", "ok", "fallback", "n_pts", "t_ffs_s", "t_align_s"}
           payload = depth_0 frame (224,224,3) float16
           {"type": "ready" | "ack" | "error", ...}
Everything this process prints goes to stderr. Stdout carries only the protocol.

    ~/miniforge3/envs/ffs/bin/python UMIFT_Data/ffs_depth/live_server.py --config /path/init.json
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IR_SHAPE = (480, 640)


def _proto_streams():
    """Binary stdout for the protocol; fd 1 is then pointed at stderr so stray prints (torch, open3d,
    C extensions) cannot corrupt the stream."""
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return sys.stdin.buffer, out


def read_msg(inp):
    h = inp.read(4)
    if len(h) < 4:
        return None, b""
    n = struct.unpack("<I", h)[0]
    hdr = json.loads(inp.read(n))
    size = int(hdr.get("payload_bytes", 0))
    payload = inp.read(size) if size else b""
    if len(payload) != size:
        return None, b""
    return hdr, payload


def write_msg(out, hdr: dict, payload: bytes = b""):
    hdr = dict(hdr, payload_bytes=len(payload))
    b = json.dumps(hdr).encode()
    out.write(struct.pack("<I", len(b)) + b + payload)
    out.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON written by ffsA_obs.py (see FfsAWorkerConfig there)")
    a = ap.parse_args()
    inp, out = _proto_streams()
    cfg = json.loads(Path(a.config).read_text())
    try:
        sys.path.insert(0, str(HERE))
        import ffs_episode as fe  # FFS imports its own top-level `core`; live.py loads ours as ffsA_core
        ffs = fe.FFS(Path(cfg.get("ffs_repo", str(fe.DEFAULT_FFS_REPO))), cfg.get("ffs_model", "23-36-37"),
                     int(cfg.get("ffs_iters", 8)), int(cfg.get("ffs_max_disp", 192)))
        sys.path.insert(0, str(HERE / "defects_A"))
        import live as L
        intr = cfg["intrinsics"]
        tm = np.load(cfg["tool_mask_npz"])["tool_mask"]
        la = L.LiveA(cfg["baseline_npz"], intr["fx"], intr["fy"], intr["ppx"], intr["ppy"], cfg["fB"], tm)
        z = np.zeros(IR_SHAPE, np.uint8)
        for _ in range(2):  # warm-up (cudnn autotune, first-call allocations)
            ffs(z[None], z[None])
        la.reset()
    except Exception as e:
        write_msg(out, {"type": "error", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})
        raise
    write_msg(out, {"type": "ready", "pid": os.getpid(), "grid": list(la.sp.shape)})
    n = IR_SHAPE[0] * IR_SHAPE[1]
    while True:
        hdr, payload = read_msg(inp)
        if hdr is None or hdr.get("type") == "close":
            break
        if hdr["type"] == "reset":
            la.reset()
            write_msg(out, {"type": "ack"})
            continue
        try:
            ir1 = np.frombuffer(payload[:n], np.uint8).reshape(IR_SHAPE)
            ir2 = np.frombuffer(payload[n:2 * n], np.uint8).reshape(IR_SHAPE)
            t0 = time.perf_counter()
            d = ffs(ir1[None], ir2[None])[0]
            t_ffs = time.perf_counter() - t0
            r = la.process(d[:: fe.DS, :: fe.DS], np.asarray(hdr["T_fixture_cam0"], float).reshape(4, 4))
            write_msg(out, {"type": "result", "id": hdr.get("id"), "fit": r["fit"], "ok": r["ok"],
                            "fallback": r["fallback"], "n_pts": r["n_pts"], "t_ffs_s": t_ffs,
                            "t_align_s": r["t_align_s"]}, r["img"].tobytes())
        except Exception as e:
            write_msg(out, {"type": "error", "id": hdr.get("id"), "error": f"{type(e).__name__}: {e}",
                            "trace": traceback.format_exc()})


if __name__ == "__main__":
    main()
