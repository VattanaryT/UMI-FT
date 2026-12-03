"""Approach A on ROBOT rollouts: data access for umift_env_runner D405RawRecorder episodes.

Episode folder: <control_log>/<name>/d405_raw/{infrared_1,infrared_2,depth,color}.raw + manifest.json
Robot pose: <info.server_episode_folder>/robot_data_0.json (ManipServer, ~500 Hz, ts_pose_fb =
TCP in UR base = right_base, pose7 [x,y,z,qw,qx,qy,qz]; lenient JSON). Camera times
(rs_timestamp_ms, host clock) -> server clock by a linear fit of manifest clock_sync.

Camera pose = T_fixture_from_right_base @ T_base_tcp(t) @ T_tcp_cam.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

CONTROL_LOG = Path("/mnt/data/umidata/ft/data/control_log")
OUT_R = C.PROTO / "defects" / "A_robot"
EPISODES = [
    "stringer_v3.5__hist__no_dagger__reviewed__epoch=0135-train_loss=0.014_2026-11-17_17-53-43",
    "stringer_v3.5__hist__no_dagger__reviewed__epoch=0135-train_loss=0.014_2026-11-17_17-56-28",
    "stringer_v3.5__hist__dagger_123__reviewed__0.2__epoch=0060-train_loss=0.019_2026-11-17_17-59-54",
    "stringer_v3.5__hist__dagger_123__reviewed__0.2__epoch=0060-train_loss=0.019_2026-11-17_18-04-59",
    "stringer_v3.5__hist__dagger_123__reviewed__0.2__epoch=0060-train_loss=0.019_2026-11-17_18-10-10",
]


def short_name(name):
    return name.split("__")[2] + "_" + name[-8:]  # e.g. no_dagger_17-53-43


def T_fixture_from_right_base():
    sys.path.insert(0, str(C.fe.WS / "UMI-FT"))
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
    return load_workcell_extrinsics().T_fixture_from_right_base


def quat_wxyz_to_R(q):
    from scipy.spatial.transform import Rotation as Rot
    q = np.asarray(q)
    return Rot.from_quat(np.concatenate([q[..., 1:4], q[..., :1]], -1)).as_matrix()


class RobotEpisode:
    def __init__(self, name: str):
        self.name = name
        self.dir = CONTROL_LOG / name
        m = json.load(open(self.dir / "d405_raw" / "manifest.json"))
        self.m = m
        self.st = m["streams"]
        self.T = self.st["infrared_1"]["frame_count"]
        intr = m["device"]["intrinsics"]["infrared_1"]
        self.fx, self.fy, self.cx, self.cy = intr["fx"], intr["fy"], intr["ppx"], intr["ppy"]
        self.baseline = abs(m["device"]["extrinsics"]["infrared_1_to_infrared_2"]["translation_m"][0])
        self.fB = self.fx * self.baseline
        self.depth_scale = m["device"]["depth_scale"]
        cs = m["clock_sync"]
        h = np.array([c["host_s"] for c in cs])
        s = np.array([c["server_s"] for c in cs])
        self.clock = np.polyfit(h, s, 1)  # server = a*host + b
        self.clock_resid_ms = float(np.max(np.abs(np.polyval(self.clock, h) - s)) * 1000)
        f = self.st["infrared_1"]["frames"]
        self.host_t = np.array([fr["timestamp_sec"] for fr in f])
        self.rs_t = np.array([fr["rs_timestamp_ms"] for fr in f]) / 1000
        self.server_t = np.polyval(self.clock, self.rs_t)  # capture time on the ManipServer clock
        self._mm = {}
        self.server_folder = Path(m["info"]["server_episode_folder"])
        self._load_robot()
        v, uu = np.mgrid[0:C.H, 0:C.W]
        self.rays = np.stack([(uu * C.fe.DS - self.cx) / self.fx, (v * C.fe.DS - self.cy) / self.fy,
                              np.ones_like(uu, float)], -1)
        self.tool_mask = None

    # ------------------------------------------------------------------ raw images
    def _raw(self, stream):
        if stream not in self._mm:
            self._mm[stream] = np.memmap(self.dir / "d405_raw" / f"{stream}.raw", np.uint8, "r")
        return self._mm[stream]

    def frame(self, stream, i):
        fr = self.st[stream]["frames"][i]
        a = self._raw(stream)[fr["offset"]:fr["offset"] + fr["length"]]
        if stream in ("infrared_1", "infrared_2"):
            return a.reshape(480, 640)
        if stream == "depth":
            return a.view(np.uint16).reshape(480, 640)
        return a.reshape(480, 640, 3)

    # ------------------------------------------------------------------ robot pose
    def _load_robot(self):
        txt = open(self.server_folder / "robot_data_0.json").read()
        ts = np.array(re.findall(r'"robot_time_stamps":\s*([-0-9.eE+]+)', txt), float) / 1000
        P = np.array([list(map(float, s.split(","))) for s in re.findall(r'"ts_pose_fb":\s*\[([^\]]*)\]', txt)])
        assert len(ts) == len(P), (len(ts), len(P))
        o = np.argsort(ts)
        self.rob_t, self.rob_p = ts[o], P[o]
        q = self.rob_p[:, 3:]
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        # make quaternions sign-continuous for interpolation
        for k in range(1, len(q)):
            if np.dot(q[k], q[k - 1]) < 0:
                q[k] = -q[k]
        self.rob_q = q

    def T_base_tcp(self, t):
        """TCP pose in right_base at server time t (s): linear position, normalised-lerp quaternion."""
        k = int(np.clip(np.searchsorted(self.rob_t, t), 1, len(self.rob_t) - 1))
        t0, t1 = self.rob_t[k - 1], self.rob_t[k]
        a = float(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))
        p = (1 - a) * self.rob_p[k - 1, :3] + a * self.rob_p[k, :3]
        q = (1 - a) * self.rob_q[k - 1] + a * self.rob_q[k]
        T = np.eye(4)
        T[:3, :3] = quat_wxyz_to_R(q / np.linalg.norm(q))
        T[:3, 3] = p
        return T

    def robot_gap(self, t):
        """distance (s) from t to the nearest robot sample (sanity)."""
        k = int(np.clip(np.searchsorted(self.rob_t, t), 1, len(self.rob_t) - 1))
        return min(abs(t - self.rob_t[k - 1]), abs(self.rob_t[k] - t))

    # ------------------------------------------------------------------ depth / clouds
    def load_disp(self, path=None):
        path = path or (OUT_R / "disp_cache" / self.name / "disp_ffs.npz")
        c = np.load(path)
        self.disp = c["disp"]
        dd = self.disp[:: max(1, self.T // 200)].astype(np.float32)
        tm = (np.std(dd, axis=0) < 1.0) & (np.median(dd, axis=0) > self.fB / 0.17)
        import cv2
        self.tool_mask = cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        return self

    def depth(self, i, tool=True):
        Z = self.fB / np.maximum(self.disp[i].astype(np.float32), 1e-3)
        xs = np.arange(0, 640, C.fe.DS)[None, :]
        Z[((xs - self.disp[i]) < 0) | (Z < C.fe.ZMIN) | (Z > C.fe.ZMAX)] = np.nan
        if tool and self.tool_mask is not None:
            Z[self.tool_mask] = np.nan
        return Z

    def cloud_cam(self, Z):
        ok = np.isfinite(Z).ravel()
        return (self.rays * Z[..., None]).reshape(-1, 3)[ok], np.flatnonzero(ok)
