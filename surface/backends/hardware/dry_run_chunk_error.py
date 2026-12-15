"""Open-loop chunk error of a dry-run zarr against the recorded demo.

The chunk is the first exec_horizon steps, one RGB frame apart. That is the
slice the runner would send. Positions are the decoded nominal TCP. The split
uses the outward field normal at the demo TCP. Virtual-target depth is the
normal component of (predicted VT - demo VT). Heading is the geodesic angle
at the last step of that chunk.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
import zarr

from surface.eval.openloop_lib import geodesic_deg


def score_episode(episode: Path, steps: int | None = None) -> dict:
    episode = Path(episode)
    cfg = yaml.safe_load((episode.parent / "launch_resolved.yaml").read_text())
    n_steps = int(cfg["exec_horizon"] if steps is None else steps)
    group = zarr.open(str(episode), mode="r")
    src = zarr.open(cfg["start_dataset"], mode="r")["data"][cfg["start_episode"]]
    return _score(group, src, cfg, n_steps)


def _score(group, src, cfg: dict, n_steps: int) -> dict:
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
    from surface.backends.hardware.r1rel_local import clamp_inward_normal
    from surface.field.fixb_field import FixBMoldField

    T = np.asarray(load_workcell_extrinsics(cfg["extrinsics"]).T_fixture_from_right_base, dtype=np.float64)
    field = FixBMoldField(cfg["field"])
    rgb_t = np.squeeze(np.asarray(src["rgb_time_stamps_0"], dtype=np.float64))
    robot_t = np.squeeze(np.asarray(src["robot_time_stamps_0"], dtype=np.float64))
    demo = np.asarray(src["ts_pose_fb_0"], dtype=np.float64)
    demo_vt = np.asarray(src["ts_pose_virtual_target_0"], dtype=np.float64)
    pos, tang, normal, depth, heading = [], [], [], [], []
    refused = 0
    horizons = 0
    for key in sorted(group.keys(), key=_horizon_index):
        if not str(key).startswith("horizon_"):
            continue
        node = group[key]
        horizons += 1
        guard = str(node.attrs.get("guard") or "")
        if guard.startswith("REFUSED"):
            refused += 1
        rgb_id = int(node.attrs["source_rgb_id"])
        nominal = np.asarray(node["action"]["ts_nominal_targets_0"], dtype=np.float64)
        virtual = np.asarray(node["action"]["ts_virtual_targets_0"], dtype=np.float64)
        take = [k for k in range(min(n_steps, len(nominal))) if rgb_id + k < len(rgb_t)]
        if not take:
            continue
        times = rgb_t[rgb_id + np.asarray(take)]
        robot_i = np.clip(np.searchsorted(robot_t, times), 0, len(demo) - 1)
        demo_p, demo_R = _pose(demo[robot_i])
        pred_p, pred_R = _se3_to_fixture(nominal[take], T)
        vt_p, _vt_R = _se3_to_fixture(virtual[take], T)
        demo_vt_p, _demo_vt_R = _pose(demo_vt[robot_i])
        outward = -clamp_inward_normal(field, demo_p)
        delta = pred_p - demo_p
        along = np.sum(delta * outward, axis=1)
        pos.append(np.linalg.norm(delta, axis=1) * 1e3)
        normal.append(np.abs(along) * 1e3)
        tang.append(np.linalg.norm(delta - along[:, None] * outward, axis=1) * 1e3)
        depth.append(np.abs(np.sum((vt_p - demo_vt_p) * outward, axis=1)) * 1e3)
        heading.append(float(geodesic_deg(pred_R[-1], demo_R[-1])))
    return {
        "run": cfg.get("run"),
        "episode": cfg.get("start_episode"),
        "horizons": horizons,
        "refused": refused,
        "steps": n_steps,
        "position_mm": _pct(np.concatenate(pos) if pos else np.zeros(0)),
        "tangential_mm": _pct(np.concatenate(tang) if tang else np.zeros(0)),
        "normal_mm": _pct(np.concatenate(normal) if normal else np.zeros(0)),
        "vt_depth_mm": _pct(np.concatenate(depth) if depth else np.zeros(0)),
        "final_heading_deg": _pct(np.asarray(heading, dtype=np.float64)),
    }


def _horizon_index(key) -> int:
    try:
        return int(str(key).split("_", 1)[1])
    except ValueError:
        return 10**9


def _pose(pose7: np.ndarray):
    from scipy.spatial.transform import Rotation

    pose7 = np.asarray(pose7, dtype=np.float64).reshape(-1, 7)
    xyzw = np.concatenate([pose7[:, 4:7], pose7[:, 3:4]], axis=1)
    return pose7[:, :3], Rotation.from_quat(xyzw).as_matrix()


def _se3_to_fixture(mats: np.ndarray, T_fix_from_base: np.ndarray):
    mats = np.asarray(mats, dtype=np.float64)
    p = (T_fix_from_base[:3, :3] @ mats[:, :3, 3].T).T + T_fix_from_base[:3, 3]
    R = np.einsum("ij,njk->nik", T_fix_from_base[:3, :3], mats[:, :3, :3])
    return p, R


def _pct(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0, "p50": None, "p90": None}
    return {
        "n": int(values.size),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
    }
