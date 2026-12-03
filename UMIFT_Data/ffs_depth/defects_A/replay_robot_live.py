#!/usr/bin/env python3
"""Replay a recorded robot rollout (umift_env_runner record_d405_raw) through the live ffsA path
(PyriteEnvSuites/envs/task/ffsA_obs.py + live_server.py in the `ffs` env), in real time, and save
the results. Runs in the `pyrite` env after `source worktrees/activate.sh UMI-FT-standard_bc`.

    python replay_robot_live.py <control_log episode name> <seconds> <out.npz>
"""
import json, re, sys, time
from pathlib import Path
import numpy as np, zarr
from PyriteEnvSuites.envs.task import ffsA_obs as F
from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics

name = sys.argv[1]; seconds = float(sys.argv[2]); out_npz = sys.argv[3]
d = Path("/mnt/data/umidata/ft/data/control_log") / name / "d405_raw"
m = json.load(open(d / "manifest.json"))
st = m["streams"]
cs = m["clock_sync"]; h = np.array([c["host_s"] for c in cs]); s = np.array([c["server_s"] for c in cs])
a, b = np.polyfit(h, s, 1)
print("clock slope", a, "resid ms", 1000 * np.max(np.abs(np.polyval([a, b], h) - s)))
off = float(np.mean(s - h))
txt = open(Path(m["info"]["server_episode_folder"]) / "robot_data_0.json").read()
ts = np.array(re.findall(r'"robot_time_stamps":\s*([-0-9.eE+]+)', txt), float) / 1000
P = np.array([list(map(float, x.split(","))) for x in re.findall(r'"ts_pose_fb":\s*\[([^\]]*)\]', txt)])
o = np.argsort(ts); ts, P = ts[o], P[o]
mm = {k: np.memmap(d / f"{k}.raw", np.uint8, "r") for k in ("infrared_1", "infrared_2")}
def fr(k, i):
    f = st[k]["frames"][i]; return np.asarray(mm[k][f["offset"]:f["offset"] + f["length"]]).reshape(480, 640)
used = []
def pose_at(t):
    used.append(t); return F.interp_pose7(ts, P, t)
cfg = F.FfsAConfig(baseline_npz="/mnt/data/umidata/ft/ffs_depth_proto/policy_inputs/stringer_v3.5_base/baseline_all.npz",
                   frame_stride=6, log_path=None)
src = F.FfsADepthSource(cfg, m["device"], load_workcell_extrinsics().T_fixture_from_right_base, pose_at,
                        server_now_s=lambda: time.time() + off)
src.start()
src.reset()
T = st["infrared_1"]["frame_count"]
n = min(T, int(seconds * 15))
f0 = st["infrared_1"]["frames"]
t_start = time.time(); rs0 = f0[0]["rs_timestamp_ms"] / 1000
windows = []
for i in range(n):
    rs = f0[i]["rs_timestamp_ms"] / 1000
    while time.time() - t_start < rs - rs0:   # real time
        time.sleep(0.002)
    src.on_frameset({"infrared_1": fr("infrared_1", i), "infrared_2": fr("infrared_2", i),
                     "infrared_1_rs_timestamp_ms": rs * 1000, "infrared_1_rs_frame_number": f0[i]["rs_frame_number"]})
    if i % 15 == 0 and i > 0:
        imgs, wts = src.get_last_k(91)   # depth window: (10-1)*10+1 at ds 5 x slow-down 2
        windows.append(imgs[::10].copy())
time.sleep(1.0)
print(src.summary())
res_ts = np.array(src._res_ts); res_img = np.stack(src._res_img)
# pose-time mapping check: the robot_align mapping was polyval([a,b], rs) + dt
print("server_t mapping diff vs polyfit (ms, median):", 1000 * np.median(np.array(used[:50]) - (np.polyval([a, b], np.array(used[:50]) - off - src.capture_dt) + src.capture_dt)))
np.savez_compressed(out_npz, res_ts=res_ts, res_img=res_img, windows=np.stack(windows) if windows else np.zeros(0),
                    rs_all=np.array([x["rs_timestamp_ms"] / 1000 for x in f0[:n]]))
src.close()
