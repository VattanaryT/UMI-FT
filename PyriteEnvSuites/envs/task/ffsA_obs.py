"""Live depth_0 for "ffsA" checkpoints: FFS stereo depth + approach-A defect residual.

Training data (UMIFT_Data/ffs_depth/build_policy_dataset.py) put this into depth_0:
  ch0 FFS depth [m] (0 = invalid), ch1 0.25 + defect_mm * 0.25 / 8, ch2 0.5 * valid,
  (224,224,3) float16, computed on every 3rd camera frame (5 fps in demo time). Every camera frame
  in between holds the latest computed frame (zero-order hold). The start pad repeats the first one.

This module produces the same thing on the robot:
  - The D405 capture thread hands every frameset to ``on_frameset``. Every ``frame_stride``-th IR pair
    (by RealSense frame number) becomes the pending job. The stride defaults to 3 x slow_down_factor:
    the robot runs slow_down_factor x slower than the demos, so this is every 3rd frame in demo time,
    as in training. A newer pending job replaces an older one that was not started yet.
  - A worker thread takes the pending job and computes the starting camera pose in the fixture frame:
        F_fixture @ T_fixture_from_right_base @ T_base_tcp(capture time + capture_dt) @ X_tcp_cam
    (calibration: PyriteConfig/tasks/umift/ffsA_robot_d405.npz). It then sends the IR pair and the
    pose to UMIFT_Data/ffs_depth/live_server.py, which runs in the ``ffs`` conda env
    (FFS + defects_A/live.py, the same code that built the training data).
  - ``get_last_k(k)`` builds the policy's depth window. Each of the last k camera frames gets the
    newest finished result whose capture time is not after that frame. That is the training
    zero-order hold. Frames older than the first result get the first result (like the start pad).
    The only extra delay is that the newest frames see a result only once it has been computed
    (about 0.15 s).

The baseline must be the ``baseline_all.npz`` of the dataset the checkpoint was trained on
(``ffs_depth_proto/policy_inputs/<dataset>/``).
"""
from __future__ import annotations

import bisect
import json
import os
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

UMIFT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SERVER = UMIFT_ROOT / "UMIFT_Data" / "ffs_depth" / "live_server.py"
DEFAULT_CALIB = UMIFT_ROOT / "PyriteConfig" / "tasks" / "umift" / "ffsA_robot_d405.npz"
DEFAULT_FFS_PYTHON = Path.home() / "miniforge3" / "envs" / "ffs" / "bin" / "python"
OUT_HW = (224, 224)
DEPTH_CLIP = 0.5
IR_HW = (480, 640)


def invalid_frame() -> np.ndarray:
    """depth_0 frame with nothing valid: what build_policy_dataset.encode gives for NaN inputs."""
    img = np.zeros((*OUT_HW, 3), np.float16)
    img[..., 1] = 0.25
    return img


def quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(q, float) / np.linalg.norm(q))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def interp_pose7(ts: np.ndarray, poses: np.ndarray, t: float, max_gap_s: float = 0.05) -> Optional[np.ndarray]:
    """TCP pose (4x4) at time t from pose7 rows [x,y,z,qw,qx,qy,qz] sampled at ts (ascending).
    Linear position and normalised-lerp quaternion, as defects_A/robot_common.RobotEpisode.T_base_tcp.
    None if t is more than max_gap_s outside the samples."""
    ts = np.asarray(ts, float)
    if len(ts) == 0 or t < ts[0] - max_gap_s or t > ts[-1] + max_gap_s:
        return None
    k = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)) if len(ts) > 1 else 0
    if len(ts) == 1:
        p, q = poses[0, :3], poses[0, 3:7]
    else:
        t0, t1 = ts[k - 1], ts[k]
        a = float(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))
        q0, q1 = np.asarray(poses[k - 1, 3:7], float), np.asarray(poses[k, 3:7], float)
        if np.dot(q0, q1) < 0:
            q1 = -q1
        p = (1 - a) * poses[k - 1, :3] + a * poses[k, :3]
        q = (1 - a) * q0 + a * q1
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_R(q)
    T[:3, 3] = p
    return T


@dataclass
class FfsAConfig:
    baseline_npz: str                       # policy_inputs/<training dataset>/baseline_all.npz
    frame_stride: int = 6                   # 3 x slow_down_factor
    calib_npz: str = str(DEFAULT_CALIB)
    ffs_python: str = str(DEFAULT_FFS_PYTHON)
    server_script: str = str(DEFAULT_SERVER)
    start_timeout_s: float = 180.0
    keep_results: int = 400                 # finished results kept for the zero-order hold
    log_path: Optional[str] = None          # worker stderr (default: a temp file)
    extra: Dict = field(default_factory=dict)  # passed to live_server (ffs_model, ffs_iters, ...)


class FfsADepthSource:
    """See the module docstring. Thread-safe: on_frameset (capture thread), the worker thread and
    get_last_k (control loop) share state under one lock."""

    def __init__(self, cfg: FfsAConfig, stream_info: Dict, T_fixture_from_right_base: np.ndarray,
                 pose_at: Callable[[float], Optional[np.ndarray]], server_now_s: Callable[[], float]):
        """stream_info: D405 description (ManipServerLayupEnv.get_d405_stream_info()), needs the
        infrared_1 intrinsics and the infrared_1 -> infrared_2 extrinsics.
        pose_at(server_t) -> 4x4 TCP pose in the right arm base at ManipServer time server_t, or None.
        server_now_s() -> ManipServer clock now (s)."""
        self.cfg = cfg
        if not Path(cfg.baseline_npz).is_file():
            raise FileNotFoundError(f"ffsA baseline not found: {cfg.baseline_npz}")
        cal = np.load(cfg.calib_npz, allow_pickle=True)
        self.X = np.asarray(cal["X_tcp_cam"], float)
        self.F = np.asarray(cal["F_fixture"], float)
        self.capture_dt = float(cal["capture_dt_s"])
        self.serial = str(cal["d405_serial"]) if "d405_serial" in cal else None
        self.Tfb = np.asarray(T_fixture_from_right_base, float)
        self.pose_at, self.server_now_s = pose_at, server_now_s
        intr = stream_info.get("intrinsics", {}).get("infrared_1")
        ext = stream_info.get("extrinsics", {}).get("infrared_1_to_infrared_2")
        if not intr or not ext:
            raise RuntimeError("D405 IR streams are not open (need infrared_1 intrinsics and IR1->IR2 extrinsics)")
        if self.serial and str(stream_info.get("serial")) != self.serial:
            print(f"[ffsA] WARNING: D405 serial {stream_info.get('serial')} != calibrated {self.serial}; "
                  "hand-eye calibration and tool mask may not apply")
        self.intr = {k: float(intr[k]) for k in ("fx", "fy", "ppx", "ppy")}
        self.fB = self.intr["fx"] * abs(float(ext["translation_m"][0]))
        self._tool_mask_npz = cfg.calib_npz
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._frame_ts: Deque[float] = deque(maxlen=4096)      # every camera frame (rs time, s)
        self._res_ts: List[float] = []                          # finished results, capture time (rs s), sorted
        self._res_img: List[np.ndarray] = []
        self._first_img: Optional[np.ndarray] = None
        self._pending = None
        self._reset_requested = False
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._new_stats()
        self.error: Optional[str] = None

    def _new_stats(self) -> None:
        self.stats = dict(sent=0, done=0, ok=0, fallback=0, skipped_no_pose=0, errors=0, replaced=0,
                          last_fit=float("nan"), last_latency_s=float("nan"), t_ffs_s=deque(maxlen=200),
                          t_align_s=deque(maxlen=200), latency_s=deque(maxlen=200))

    # ------------------------------------------------------------------ process
    def start(self) -> None:
        init = dict(self.cfg.extra, baseline_npz=self.cfg.baseline_npz, tool_mask_npz=self._tool_mask_npz,
                    intrinsics=self.intr, fB=self.fB)
        fd, cfg_path = tempfile.mkstemp(prefix="ffsA_init_", suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(init, f)
        log_path = self.cfg.log_path or tempfile.mkstemp(prefix="ffsA_worker_", suffix=".log")[1]
        self.log_path = log_path
        env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("FFSA_OMP_THREADS", "4"))
        env.pop("PYTHONPATH", None)  # the ffs env must not pick up pyrite-side packages
        self._log_f = open(log_path, "ab")
        self._proc = subprocess.Popen([self.cfg.ffs_python, self.cfg.server_script, "--config", cfg_path],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log_f,
                                      env=env, cwd=str(Path(self.cfg.server_script).parent))
        hdr, _ = self._recv(timeout_s=self.cfg.start_timeout_s)
        if hdr is None or hdr.get("type") != "ready":
            self.close()
            raise RuntimeError(f"ffsA worker failed to start: {hdr and hdr.get('error')} (log: {log_path})")
        print(f"[ffsA] worker ready (pid {hdr.get('pid')}, fB {self.fB:.3f} px*m, stride {self.cfg.frame_stride}, "
              f"log {log_path})")
        self._thread = threading.Thread(target=self._loop, name="ffsA", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._send({"type": "close"})
                    self._proc.wait(timeout=5)
            except Exception:
                pass
            if self._proc.poll() is None:
                self._proc.kill()
            self._proc = None

    def _send(self, hdr: Dict, payload: bytes = b"") -> None:
        b = json.dumps(dict(hdr, payload_bytes=len(payload))).encode()
        self._proc.stdin.write(struct.pack("<I", len(b)) + b + payload)
        self._proc.stdin.flush()

    def _read_exact(self, n: int, deadline: float) -> Optional[bytes]:
        buf = b""
        fd = self._proc.stdout.fileno()
        import select
        while len(buf) < n:
            left = deadline - time.time()
            if left <= 0 or self._proc.poll() is not None and not select.select([fd], [], [], 0)[0]:
                return None
            r, _, _ = select.select([fd], [], [], min(left, 0.5))
            if r:
                chunk = os.read(fd, n - len(buf))
                if not chunk:
                    return None
                buf += chunk
        return buf

    def _recv(self, timeout_s: float):
        deadline = time.time() + timeout_s
        h = self._read_exact(4, deadline)
        if h is None:
            return None, b""
        hb = self._read_exact(struct.unpack("<I", h)[0], deadline)
        if hb is None:
            return None, b""
        hdr = json.loads(hb)
        n = int(hdr.get("payload_bytes", 0))
        payload = self._read_exact(n, deadline) if n else b""
        return hdr, (payload or b"")

    # ------------------------------------------------------------------ capture thread
    def on_frameset(self, raw: Dict) -> None:
        """Called by D405VisionRingBuffer for every frameset (arrays alias librealsense buffers)."""
        ts_ms = raw.get("infrared_1_rs_timestamp_ms")
        if ts_ms is None or "infrared_1" not in raw or "infrared_2" not in raw:
            return
        t = float(ts_ms) / 1000.0
        host = time.time()
        with self._cv:
            self._frame_ts.append(t)
            if int(raw.get("infrared_1_rs_frame_number", 0)) % self.cfg.frame_stride != 0:
                return
            if self._pending is not None:
                self.stats["replaced"] += 1
            self._pending = (np.array(raw["infrared_1"], np.uint8, copy=True),
                             np.array(raw["infrared_2"], np.uint8, copy=True), t, host)
            self._cv.notify()

    # ------------------------------------------------------------------ worker thread
    def reset(self) -> None:
        """New episode: the worker forgets its last converged alignment (it only seeds the fallback),
        and the stats restart. Finished results are kept: the policy's history window reaches back
        before the episode start, where training repeated the first frame (start pad)."""
        with self._cv:
            self._new_stats()
            self._reset_requested = True
            self._cv.notify()

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._cv:
                while self._pending is None and not self._reset_requested and not self._stop.is_set():
                    self._cv.wait(timeout=0.5)
                if self._stop.is_set():
                    return
                do_reset = self._reset_requested
                self._reset_requested = False
                job, self._pending = self._pending, None
            try:
                if do_reset:
                    self._send({"type": "reset"})
                    self._recv(timeout_s=10)
                if job is None:
                    continue
                ir1, ir2, t_cap, host_at_arrival = job
                # rs timestamps are on the host clock (global time); map to the ManipServer clock now.
                server_t = t_cap + (self.server_now_s() - time.time()) + self.capture_dt
                T_bt = self.pose_at(server_t)
                if T_bt is None:
                    self.stats["skipped_no_pose"] += 1
                    continue
                T0 = self.F @ self.Tfb @ T_bt @ self.X
                self.stats["sent"] += 1
                self._send({"type": "frame", "id": self.stats["sent"], "T_fixture_cam0": T0.ravel().tolist()},
                           ir1.tobytes() + ir2.tobytes())
                hdr, payload = self._recv(timeout_s=10)
                if hdr is None:
                    raise RuntimeError(f"no reply from ffsA worker (log: {self.log_path})")
                if hdr.get("type") != "result":
                    self.stats["errors"] += 1
                    self.error = hdr.get("error")
                    print(f"[ffsA] worker error: {self.error}")
                    continue
                img = np.frombuffer(payload, np.float16).reshape(*OUT_HW, 3).copy()
                with self._cv:
                    k = bisect.bisect_right(self._res_ts, t_cap)
                    self._res_ts.insert(k, t_cap)
                    self._res_img.insert(k, img)
                    if self._first_img is None:
                        self._first_img = img
                    if len(self._res_ts) > self.cfg.keep_results:
                        del self._res_ts[0], self._res_img[0]
                    s = self.stats
                    s["done"] += 1
                    s["ok"] += int(hdr["ok"])
                    s["fallback"] += int(hdr["fallback"])
                    s["last_fit"] = float(hdr["fit"])
                    s["last_latency_s"] = time.time() - host_at_arrival
                    s["t_ffs_s"].append(hdr["t_ffs_s"])
                    s["t_align_s"].append(hdr["t_align_s"])
                    s["latency_s"].append(s["last_latency_s"])
                    self._cv.notify_all()
            except Exception as e:  # keep the control loop alive; get_last_k keeps serving old results
                self.stats["errors"] += 1
                self.error = f"{type(e).__name__}: {e}"
                print(f"[ffsA] {self.error}")
                if self._proc is None or self._proc.poll() is not None:
                    print(f"[ffsA] worker exited (log: {self.log_path}); depth_0 frozen at the last result")
                    return

    # ------------------------------------------------------------------ control loop
    def wait_first_result(self, timeout_s: float = 30.0) -> bool:
        deadline = time.time() + timeout_s
        with self._cv:
            while self._first_img is None and time.time() < deadline:
                self._cv.wait(timeout=0.2)
            return self._first_img is not None

    def get_last_k(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """(k,224,224,3) float16 depth_0 frames for the last k camera frames, and their times (s)."""
        k = max(int(k), 1)
        with self._lock:
            ts = list(self._frame_ts)[-k:]
            res_ts, res_img, first = list(self._res_ts), list(self._res_img), self._first_img
        if not ts:
            return np.stack([invalid_frame()] * k), np.zeros(k)
        while len(ts) < k:
            ts.insert(0, ts[0])
        out = np.empty((k, *OUT_HW, 3), np.float16)
        for i, t in enumerate(ts):
            j = bisect.bisect_right(res_ts, t + 1e-6) - 1
            out[i] = res_img[j] if j >= 0 else (first if first is not None else invalid_frame())
        return out, np.asarray(ts, np.float64)

    def summary(self) -> str:
        s = self.stats
        med = lambda d: 1000 * float(np.median(d)) if len(d) else float("nan")
        return (f"[ffsA] done {s['done']}/{s['sent']} ok {s['ok']} fallback {s['fallback']} last fit {s['last_fit']:.2f} | "
                f"ffs {med(s['t_ffs_s']):.0f} ms align {med(s['t_align_s']):.0f} ms latency {med(s['latency_s']):.0f} ms | "
                f"no-pose {s['skipped_no_pose']} replaced {s['replaced']} errors {s['errors']}")
