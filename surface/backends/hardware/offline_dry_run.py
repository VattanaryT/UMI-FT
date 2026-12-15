"""Replay one recorded episode through the r1rel decode. No robot.

Writes <rollouts>/dry/<date>/<run>/ep_NNN. It does not create the hardware log_dir.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import zarr


def dry_log_dir(cfg: dict) -> Path:
    real = Path(cfg["log_dir"])
    return real.parent.parent / "dry" / real.parent.name / real.name


def run(cfg: dict) -> Path:
    if cfg.get("mode") != "r1rel_local":
        raise RuntimeError("dry-run is the r1rel_local decode")
    out = dict(cfg)
    dest = dry_log_dir(cfg)
    if dest == Path(cfg["log_dir"]):
        raise RuntimeError("dry-run log dir collided with the hardware log")
    out["log_dir"] = str(dest)
    from surface.backends.hardware.launch import apply, prepare_episode_log, stage_record

    stage_record(out)
    apply(out)
    if os.environ.get("UMIFT_R1REL_LOCAL") != "1":
        raise RuntimeError("r1rel decode flag is off")
    ep_dir = prepare_episode_log(dest)
    print(f"[dry-run] writing {ep_dir}")
    print("[dry-run] no robot. r1rel follow, virtual-target clamp, clamp-normal check.")
    _replay(cfg, ep_dir)
    if bool(cfg.get("results", {}).get("auto_append", True)):
        from surface.backends.hardware.results_table import record_finished_episode

        record_finished_episode(ep_dir, cfg)
    return ep_dir


def _replay(cfg: dict, ep_dir: Path) -> None:
    import hydra
    import torch
    from omegaconf import OmegaConf
    from scipy.spatial.transform import Rotation

    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
    from PyriteEnvSuites.scripts.run_policy_open_loop_val_export import (
        load_policy_and_cfg,
        predict_sparse_action,
    )
    from surface.backends.hardware.mold_aware_runtime import (
        MoldAwareRuntime,
        clamp_virtual_target_xyz,
        vt_clamp_enabled,
    )
    from surface.backends.hardware.r1rel_local import (
        action21_postprocess_local,
        assert_decode_matches_clamp,
        clamp_inward_normal,
        ingest_base_poses,
        last_decode_rotation,
        reset_online_carry,
        set_packer_query_time,
    )
    from surface.field.fixb_field import FixBMoldField

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[dry-run] loading {cfg['checkpoint']} on {device}")
    policy, train_cfg = load_policy_and_cfg(cfg["checkpoint"], device)
    OmegaConf.update(train_cfg, "task.dataset.dataset_path", cfg["start_dataset"], merge=False)
    _localize_dataset(train_cfg, cfg)
    target = str(train_cfg.task.dataset._target_)
    if target.startswith("r1rel_local_dataset."):
        OmegaConf.update(
            train_cfg,
            "task.dataset._target_",
            "surface.datasets." + target,
            merge=False,
        )
    dataset = hydra.utils.instantiate(train_cfg.task.dataset)
    epi = int(str(cfg["start_episode"]).split("_")[-1])
    chosen = []
    for index, pair in enumerate(dataset.sampler.indices):
        if int(pair[0]) == epi:
            chosen.append((index, int(pair[1])))
    chosen.sort(key=lambda item: item[1])
    stride = max(1, int(cfg["exec_horizon"]))
    chosen = chosen[::stride]
    if not chosen:
        raise RuntimeError(f"{cfg['start_episode']} is not in {cfg['start_dataset']}")
    print(f"[dry-run] {len(chosen)} queries, stride {stride}")

    T_fix_from_base = np.asarray(
        load_workcell_extrinsics().T_fixture_from_right_base, dtype=np.float64
    )
    T_base_from_fix = np.linalg.inv(T_fix_from_base)
    runtime = _runtime(Path(cfg["field"]), MoldAwareRuntime, FixBMoldField)
    src = zarr.open(cfg["start_dataset"], mode="r")["data"][cfg["start_episode"]]
    group = zarr.open(str(ep_dir), mode="w-")
    group.attrs["dry_run"] = True
    group.attrs["source_episode"] = cfg["start_episode"]
    group.attrs["source_dataset"] = cfg["start_dataset"]
    pose_base, robot_t, rgb_t = _base_streams(src, T_base_from_fix, Rotation)
    reset_online_carry()
    from surface.backends.hardware.r1rel_guards import (
        field_type_name,
        note_clamp_refusal,
        refusal_decision,
    )

    streak = 0
    saved = 0
    field_type = field_type_name(runtime.field)

    for n, (index, rgb_id) in enumerate(chosen):
        obs, _action = dataset.sampler.sample_sequence(index)
        raw = predict_sparse_action(policy, obs, device)
        robot_i = _robot_index(src, rgb_id)
        _feed_packer(pose_base, robot_t, rgb_t, robot_i, ingest_base_poses)
        set_packer_query_time(float(robot_t[robot_i]))
        se3 = _pose7_to_se3(pose_base[robot_i], Rotation)
        absolute, virtual, _stiff, _eoat = action21_postprocess_local(raw, [se3], [0])
        nominal = np.asarray(absolute[0], dtype=np.float64)
        vt = np.asarray(virtual[0], dtype=np.float64)
        clamp_note = "clamp off"
        if vt_clamp_enabled():
            vt = np.array(vt, copy=True)
            clamped, report = clamp_virtual_target_xyz(
                runtime, nominal[:, :3, 3], vt[:, :3, 3], T_fix_from_base
            )
            vt[:, :3, 3] = clamped
            fired = int(np.count_nonzero(report["vt_clamp_fired"]))
            clamp_note = f"clamp fired {fired}/{len(vt)}"
        guard, angle, refused = _normal_guard(
            runtime, se3[:3, 3], T_fix_from_base, assert_decode_matches_clamp, last_decode_rotation, clamp_inward_normal
        )
        stop = False
        if refused:
            streak += 1
            stop = refusal_decision(streak) == "abort"
            note_clamp_refusal(ep_dir, n, angle, field_type, float("nan"), float(robot_t[robot_i]), stop=stop)
            shown = "n/a" if angle is None else f"{angle:.1f}"
            guard = f"HELD {shown} deg"
        else:
            streak = 0
        if cfg.get("realtime"):
            import time

            time.sleep(max(0.0, float(cfg["exec_horizon"]) * float(cfg["slow_down_factor"]) / 15.0))
        wrench = _wrench(src, rgb_id)
        horizon = group.create_group(f"horizon_{n}")
        horizon.attrs["source_rgb_id"] = int(rgb_id)
        horizon.attrs["clamp"] = clamp_note
        horizon.attrs["guard"] = guard
        obs_log = horizon.create_group("obs_inference")
        obs_log.create_dataset("ts_pose_fb_0", data=_se3_to_pose7(se3, Rotation))
        action = horizon.create_group("action")
        action.create_dataset("wrench", data=wrench)
        action.create_dataset("ts_nominal_targets_0", data=nominal)
        action.create_dataset("ts_virtual_targets_0", data=vt)
        saved += 1
        print(f"[dry-run] horizon {n} rgb {rgb_id} {clamp_note} {guard}", flush=True)
        if stop:
            print("[dry-run] 3 clamp refusals; ending the episode", flush=True)
            break
    store = getattr(group, "store", None)
    if store is not None and hasattr(store, "close"):
        store.close()
    print(f"[dry-run] saved {saved} horizons")


def _base_streams(episode, T_base_from_fix, rotation_cls):
    """Right-base pose7 for an episode whose stored TCP is in the fixture frame."""
    pose = np.asarray(episode["ts_pose_fb_0"], dtype=np.float64)
    quat_wxyz = pose[:, 3:7]
    xyzw = np.concatenate([quat_wxyz[:, 1:], quat_wxyz[:, :1]], axis=1)
    rotation = rotation_cls.from_quat(xyzw).as_matrix()
    p_base = (T_base_from_fix[:3, :3] @ pose[:, :3].T).T + T_base_from_fix[:3, 3]
    r_base = np.einsum("ij,njk->nik", T_base_from_fix[:3, :3], rotation)
    out_xyzw = rotation_cls.from_matrix(r_base).as_quat()
    pose_base = np.concatenate(
        [p_base, out_xyzw[:, 3:4], out_xyzw[:, :3]], axis=1
    )
    robot_t = np.squeeze(np.asarray(episode["robot_time_stamps_0"], dtype=np.float64))
    rgb_t = np.squeeze(np.asarray(episode["rgb_time_stamps_0"], dtype=np.float64))
    return pose_base, robot_t, rgb_t


def _feed_packer(pose_base, robot_t, rgb_t, index: int, ingest) -> None:
    """Give the follow the prefix a live buffer would already hold, plus the centered-window tail."""
    end_t = float(robot_t[index]) + 0.10
    end = int(np.searchsorted(robot_t, end_t, side="right"))
    end = min(max(end, index + 1), len(robot_t))
    rgb_end = int(np.searchsorted(rgb_t, float(robot_t[end - 1]), side="right"))
    rgb_end = min(max(rgb_end, 2), len(rgb_t))
    ingest(pose_base[:end], robot_t[:end], rgb_t[:rgb_end])


def _localize_dataset(train_cfg, cfg: dict) -> None:
    """Point checkpoint paths that lived on the cluster at the local files."""
    from omegaconf import OmegaConf

    node = train_cfg.task.dataset
    normalizer = node.get("action_normalizer_path")
    if normalizer and not Path(str(normalizer)).is_file():
        OmegaConf.update(train_cfg, "task.dataset.action_normalizer_path", cfg["normalizer"], merge=False)
        print(f"[dry-run] normalizer {normalizer} -> {cfg['normalizer']}")
    mask = node.get("long_dt_mask_path")
    if mask and not Path(str(mask)).is_file():
        local = _mask_by_name(Path(str(mask)).name)
        OmegaConf.update(train_cfg, "task.dataset.long_dt_mask_path", local, merge=False)
        print(f"[dry-run] long-dt mask {mask} -> {local}")
    flag = node.get("pose_jump_flag_path")
    if flag and not Path(str(flag)).is_file():
        OmegaConf.update(train_cfg, "task.dataset.pose_jump_flag_path", None, merge=False)
    if node.get("exclusion_stats_path"):
        OmegaConf.update(train_cfg, "task.dataset.exclusion_stats_path", None, merge=False)


def _mask_by_name(name: str) -> str:
    roots = (
        Path("/mnt/data/umidata/ft/vtevy/datasets/stringer_v4_fixb"),
        Path("/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared"),
        Path("/mnt/data/umidata/ft/vtevy/datasets/subtle_stringer_fixb/shared"),
        Path("/mnt/data/umidata/ft/vtevy/datasets/stringer_v5_fixb/shared"),
    )
    hits = [root / name for root in roots if (root / name).is_file()]
    if len(hits) != 1:
        raise RuntimeError(f"long-dt mask {name} matched {hits}")
    return str(hits[0])


def _runtime(field: Path, runtime_cls, field_cls):
    meta = field.with_name("fixb_meta.json")
    if meta.is_file():
        print(f"[dry-run] field meta {meta}")
        return runtime_cls.from_assets(
            run_type="r1_world_world", field_path=field, meta_path=meta, dry_run=True
        )
    print(f"[dry-run] {field.name} has no meta; clamp uses the field only")
    return runtime_cls(field=field_cls(field), R_off=np.eye(3), run_type="r1_world_world", dry_run=True)


def _normal_guard(runtime, tcp_xyz, T_fix_from_base, check, last_rotation, inward_normal):
    """Return ``(guard, angle_deg, refused)``. A refusal is held, not raised."""
    from surface.backends.hardware.r1rel_guards import refusal_angle_deg

    rotation = last_rotation()
    if rotation is None:
        return "follow frame missing", None, True
    p_fix = T_fix_from_base[:3, :3] @ np.asarray(tcp_xyz, dtype=np.float64) + T_fix_from_base[:3, 3]
    normal = inward_normal(runtime.field, p_fix)
    try:
        ang = check(rotation, tcp_xyz, T_fix_from_base, normal)
    except RuntimeError as exc:
        return str(exc), refusal_angle_deg(exc), True
    return f"normal {float(ang):.1f} deg", float(ang), False


def _robot_index(episode, rgb_id: int) -> int:
    query = float(np.squeeze(episode["rgb_time_stamps_0"][rgb_id]))
    times = np.squeeze(np.asarray(episode["robot_time_stamps_0"]))
    return min(int(np.searchsorted(times, query)), len(times) - 1)


def _wrench(episode, rgb_id: int) -> np.ndarray:
    query = float(np.squeeze(episode["rgb_time_stamps_0"][rgb_id]))
    times = np.squeeze(np.asarray(episode["wrench_time_stamps_0"]))
    index = min(int(np.searchsorted(times, query)), len(times) - 1)
    return np.asarray(episode["wrench_left_0"][index, :6], dtype=np.float64)


def _pose7_to_se3(pose7, rotation_cls) -> np.ndarray:
    pose7 = np.asarray(pose7, dtype=np.float64).reshape(7)
    se3 = np.eye(4)
    quat_xyzw = np.array([pose7[4], pose7[5], pose7[6], pose7[3]])
    se3[:3, :3] = rotation_cls.from_quat(quat_xyzw).as_matrix()
    se3[:3, 3] = pose7[:3]
    return se3


def _se3_to_pose7(se3, rotation_cls) -> np.ndarray:
    xyzw = rotation_cls.from_matrix(np.asarray(se3[:3, :3], dtype=np.float64)).as_quat()
    return np.array([se3[0, 3], se3[1, 3], se3[2, 3], xyzw[3], xyzw[0], xyzw[1], xyzw[2]])
