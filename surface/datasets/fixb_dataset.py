"""Dataset helpers for Fix B runs (r3 curv obs; r4 ΔR loss mask).

Put this directory on PYTHONPATH. r1/r2 keep the default UmiFTDataset.
r4 uses UmiFTDatasetR4: **same sampler indices as r2**, with a per-step loss
weight that zeros only the ΔR dims after a field-frame jump inside the chunk.
"""

from __future__ import annotations

import copy
import hashlib
import json
import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import zarr

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.sampler_umift import (
    SequenceSamplerUmiFT,
    sparse_action_indices_from_rgb_timestamps,
)
from diffusion_policy.dataset.umift_dataset import UmiFTDataset
from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer
from PyriteConfig.tasks.umift.umift_type_conversions import obs_to_obs_sample
from threadpoolctl import threadpool_limits

from surface.labels.fixb_pose_jump import load_flags, log_pose_jump_mask, loss_weight_for_query
from surface.datasets.fixb_r4_chunk_filter import FIELD_JUMP_DEG, build_episode_mask_table

# Vendored copy of the r2 Hyak fit (job 41907426, 2026-10-16). Dims 0:21 of that
# file are what r4 training must use. Refitting on today's r4 windows reproduces
# δn max 0.318 because the 0.989 m peak sits inside a scan pause the current
# sampler drops (41.5% of queries).
DEFAULT_R2_ACTION_NORMALIZER = (
    Path(__file__).resolve().parent
    / "assets"
    / "r2_sparse_normalizer_41907426.pkl"
)


def pin_r4_action_normalizer(sparse_normalizer, r2_pkl_path: str):
    """Overwrite action dims 0:21 with r2's scale, offset, and input stats.

    Dims 21:27 stay an identity normalizer (ΔR rot6d). Raises if the saved
    scale/offset do not match r2 on every dim 0:20.
    """
    path = Path(r2_pkl_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"r2_action_normalizer_path not found: {path}. "
            "r4 must load r2's action normalizer for dims 0:21, not refit them."
        )
    with path.open("rb") as f:
        r2 = pickle.load(f)
    r2p = r2.params_dict["action"]
    r4p = sparse_normalizer.params_dict["action"]
    s2 = r2p["scale"].detach().float().cpu().reshape(-1)
    o2 = r2p["offset"].detach().float().cpu().reshape(-1)
    s4 = r4p["scale"].detach().float().cpu().reshape(-1).clone()
    o4 = r4p["offset"].detach().float().cpu().reshape(-1).clone()
    if s2.numel() != 21 or s4.numel() != 27:
        raise RuntimeError(
            f"expected r2 action dim 21 and r4 action dim 27, got {s2.numel()} and {s4.numel()}"
        )
    s4[:21] = s2
    o4[:21] = o2
    s4[21:] = 1.0
    o4[21:] = 0.0
    stats = {}
    for key in ("min", "max", "mean", "std"):
        a = r4p["input_stats"][key].detach().float().cpu().reshape(-1).clone()
        b = r2p["input_stats"][key].detach().float().cpu().reshape(-1)
        if b.numel() != 21 or a.numel() != 27:
            raise RuntimeError(f"input_stats[{key}] dims r2={b.numel()} r4={a.numel()}")
        a[:21] = b
        stats[key] = a.numpy()
    sparse_normalizer["action"] = SingleFieldLinearNormalizer.create_manual(
        scale=s4.numpy(),
        offset=o4.numpy(),
        input_stats_dict=stats,
    )
    got_s = sparse_normalizer.params_dict["action"]["scale"].detach().float().cpu().reshape(-1)
    got_o = sparse_normalizer.params_dict["action"]["offset"].detach().float().cpu().reshape(-1)
    scale_err = torch.max(torch.abs(got_s[:21] - s2)).item()
    offset_err = torch.max(torch.abs(got_o[:21] - o2)).item()
    if scale_err > 0 or offset_err > 0:
        raise RuntimeError(
            f"pinned normalizer mismatch vs r2: max|scale|={scale_err} max|offset|={offset_err}"
        )
    if not torch.equal(got_s[21:], torch.ones(6)) or not torch.equal(got_o[21:], torch.zeros(6)):
        raise RuntimeError("ΔR dims 21:27 are not identity after pin")
    print(
        f"[UmiFTDatasetR4] action dims 0:21 pinned to {path} "
        f"(max|scale diff|=0, max|offset diff|=0); dims 21:27 identity. "
        f"δn scale={float(got_s[2]):.6g} offset={float(got_o[2]):.6g} "
        f"r2 δn max={float(stats['max'][2]):.6g}"
    )
    return sparse_normalizer


class UmiFTDatasetFixB(UmiFTDataset):
    """Run 3: add robot0_mold_curv from mold_curvature_0."""

    def raw_episodes_conversion(self, replay_buffer_raw, shape_meta):
        replay_buffer = super().raw_episodes_conversion(replay_buffer_raw, shape_meta)
        if "robot0_mold_curv" not in shape_meta.get("obs", {}):
            return replay_buffer
        for ep in replay_buffer_raw["data"].keys():
            replay_buffer["data"][ep]["obs"]["robot0_mold_curv"] = np.asarray(
                replay_buffer_raw["data"][ep]["mold_curvature_0"], dtype=np.float32
            )
        return replay_buffer


class UmiFTDatasetR4(UmiFTDataset):
    """r4: identical chunk sampling to r2; mask ΔR when the surface frame moves and the tool does not."""

    def __init__(
        self,
        shape_meta: dict,
        dataset_path: str,
        mask_delta_R_after_field_jumps: bool = True,
        field_jump_deg: float = FIELD_JUMP_DEG,
        filter_stats_path: str | None = None,
        r2_action_normalizer_path: str | None = str(DEFAULT_R2_ACTION_NORMALIZER),
        pose_jump_flag_path: str | None = None,
        **kwargs,
    ):
        self._r4_mask = bool(mask_delta_R_after_field_jumps)
        self._r4_jump_deg = float(field_jump_deg)
        self._r4_filter_stats_path = filter_stats_path
        self._r2_action_normalizer_path = r2_action_normalizer_path
        self._pose_jump_flag_path = pose_jump_flag_path
        super().__init__(shape_meta=shape_meta, dataset_path=dataset_path, **kwargs)
        self._r4_field_jump: Dict[str, np.ndarray] = {}
        self._r4_mask_stats: Dict[str, float] = {}
        if self._r4_mask:
            table = build_episode_mask_table(
                dataset_path, jump_deg=self._r4_jump_deg
            )
            self._r4_field_jump = {k: v["field_jump"] for k, v in table.items()}
            self._r4_mask_stats = self._log_delta_R_mask_fraction(train=True)
            self._write_filter_stats(split="train", stats=self._r4_mask_stats)
        self._pose_jump_flags = (
            load_flags(pose_jump_flag_path) if pose_jump_flag_path else None
        )
        self._pose_jump_stats = {}
        if self._pose_jump_flags is not None:
            self._pose_jump_stats = log_pose_jump_mask(
                self, self._pose_jump_flags, "train"
            )

    def _write_filter_stats(self, split: str, stats: dict) -> None:
        """Best-effort JSON dump; skip if path unset or filesystem is read-only (Hyak /data)."""
        if not self._r4_filter_stats_path:
            return
        path = Path(self._r4_filter_stats_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {}
            if path.exists():
                try:
                    payload = json.loads(path.read_text())
                except json.JSONDecodeError:
                    payload = {}
            payload[split] = stats
            path.write_text(json.dumps(payload, indent=2))
        except OSError as e:
            print(
                f"[UmiFTDatasetR4] skip writing filter_stats_path={path}: {e} "
                f"(mask stats already printed above)"
            )

    def _action_indices_for_query(self, epi_id: int, rgb_id: int) -> np.ndarray:
        key = f"episode_{int(epi_id)}"
        ep = self.replay_buffer["data"][key]
        action_horizon = int(self.shape_meta["sample"]["action"]["sparse"]["horizon"])
        rgb_frame_stride = int(
            self.shape_meta["sample"]["action"]["sparse"]["down_sample_steps"]
        )
        action_times = np.squeeze(np.asarray(ep["action_time_stamps"], dtype=np.float64))
        rgb_times = np.squeeze(np.asarray(ep["obs"]["rgb_time_stamps_0"], dtype=np.float64))
        action_idx, _ = sparse_action_indices_from_rgb_timestamps(
            action_times=action_times,
            rgb_times=rgb_times,
            rgb_id=int(rgb_id),
            action_horizon=action_horizon,
            rgb_frame_stride=rgb_frame_stride,
        )
        return np.asarray(action_idx, dtype=np.int64)

    def _delta_R_weight_for_query(self, epi_id: int, rgb_id: int, H: int, D: int) -> np.ndarray:
        """(H,D) weights: 1 everywhere; 0 on dims 21:27 after a field jump since chunk start."""
        w = np.ones((H, D), dtype=np.float32)
        if not self._r4_mask:
            return w
        if D == 10:
            cols = slice(4, 10)
        elif D >= 27:
            cols = slice(21, 27)
        else:
            return w
        key = f"episode_{int(epi_id)}"
        jump = self._r4_field_jump.get(key)
        if jump is None:
            return w
        try:
            action_idx = self._action_indices_for_query(epi_id, rgb_id)
        except (ValueError, IndexError):
            return w
        if len(action_idx) == 0:
            return w
        a0 = int(action_idx[0])
        for t in range(H):
            if t >= len(action_idx):
                a_t = int(action_idx[-1])
            else:
                a_t = int(action_idx[t])
            if t == 0:
                continue
            # Jump strictly after chunk start up to step t (inclusive).
            lo = a0 + 1
            hi = a_t + 1
            if lo < hi and np.any(jump[lo:hi]):
                w[t, cols] = 0.0
        return w

    def _log_delta_R_mask_fraction(self, train: bool) -> dict:
        """Scan sampler indices (no images) and report fraction of ΔR steps masked."""
        n_steps = 0
        n_masked = 0
        H = int(self.shape_meta["sample"]["action"]["sparse"]["horizon"])
        D = int(self.shape_meta["action"]["shape"][0])
        cols = slice(4, 10) if D == 10 else slice(21, 27)
        for epi_id, rgb_id in self.sampler.indices:
            w = self._delta_R_weight_for_query(epi_id, rgb_id, H, D)
            n_steps += H
            if D == 10 or D >= 27:
                n_masked += int(np.sum(w[:, cols] == 0.0) // 6)
        frac = float(n_masked / max(n_steps, 1))
        split = "train" if train else "val"
        stats = {
            "split": split,
            "n_chunks": len(self.sampler.indices),
            "n_action_steps": n_steps,
            "n_delta_R_steps_masked": n_masked,
            "frac_delta_R_steps_masked": frac,
            "field_jump_deg": self._r4_jump_deg,
            "note": (
                "Same chunks as r2 (no chunk drop). ΔR loss weight=0 from the first "
                "surface-frame change the tool rotation does not explain, through the rest of the horizon."
            ),
        }
        print(
            f"[UmiFTDatasetR4] {split} ΔR loss mask: "
            f"{n_masked}/{n_steps} steps masked ({frac:.1%}) "
            f"over {len(self.sampler.indices)} chunks "
            f"(field_jump>{self._r4_jump_deg:.0f}°)"
        )
        return stats

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if not self.threadpool_limits_is_applied:
            threadpool_limits(1)
            self.threadpool_limits_is_applied = True
        obs_dict, action_array = self.sampler.sample_sequence(idx)
        torch_data = {
            "obs": dict_apply(obs_dict, torch.from_numpy),
            "action": dict_apply(action_array, torch.from_numpy),
        }
        epi_id, rgb_id = self.sampler.indices[idx]
        act = torch_data["action"]["sparse"]
        H, D = int(act.shape[0]), int(act.shape[1])
        if self._r4_mask:
            w = self._delta_R_weight_for_query(epi_id, rgb_id, H, D)
        else:
            w = np.ones((H, D), dtype=np.float32)
        if self._pose_jump_flags is not None:
            jump = loss_weight_for_query(
                self, self._pose_jump_flags, int(epi_id), int(rgb_id), H, D
            )
            w = w * jump
        if self._r4_mask or self._pose_jump_flags is not None:
            torch_data["action_loss_weight"] = {"sparse": torch.from_numpy(w)}
        return torch_data

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSamplerUmiFT(
            shape_meta=self.shape_meta,
            replay_buffer=self.replay_buffer,
            sparse_query_frequency_down_sample_steps=self.sparse_query_frequency_down_sample_steps,
            episode_mask=self.val_mask,
            action_padding=self.action_padding,
            obs_to_obs_sample=obs_to_obs_sample,
            action_to_action_sample=self.action_to_action_sample,
            id_list=self.id_list,
            action_gap_threshold_mult=self.action_gap_threshold_mult,
            scan_pre_first_fill=self.scan_pre_first_fill,
            max_abs_pos_m=self.max_abs_pos_m,
        )
        val_set.val_mask = ~self.val_mask
        if self._r4_mask:
            val_set._r4_field_jump = self._r4_field_jump
            val_set._r4_jump_deg = self._r4_jump_deg
            val_set._r4_filter_stats_path = self._r4_filter_stats_path
            val_set._r4_mask = True
            stats = val_set._log_delta_R_mask_fraction(train=False)
            val_set._write_filter_stats(split="val", stats=stats)
        if self._pose_jump_flags is not None:
            log_pose_jump_mask(val_set, self._pose_jump_flags, "val")
        return val_set

    def get_normalizer(self, **kwargs):
        sparse, dense = super().get_normalizer(**kwargs)
        path = self._r2_action_normalizer_path
        if path:
            pin_r4_action_normalizer(sparse, path)
        return sparse, dense


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pin_r4_10(sparse_normalizer, scale, offset, src, digest: str):
    """Replace all 10 action dims, including ΔR. The file is 10-d."""
    if scale.numel() != 10 or offset.numel() != 10:
        raise RuntimeError(f"r4_10 file action dim {scale.numel()}, expected 10")
    online = sparse_normalizer.params_dict["action"]["scale"].detach().float().cpu().reshape(-1)
    if online.numel() != 10:
        raise RuntimeError(f"r4_10 online action dim {online.numel()}, expected 10")
    before = torch.max(torch.abs(online - scale)).item()
    stats = {}
    for key in ("min", "max", "mean", "std"):
        values = src["input_stats"][key].detach().float().cpu().reshape(-1)
        if values.numel() != 10:
            raise RuntimeError(f"r4_10 input_stats[{key}] dim {values.numel()}")
        stats[key] = values.numpy()
    sparse_normalizer["action"] = SingleFieldLinearNormalizer.create_manual(
        scale=scale.numpy(),
        offset=offset.numpy(),
        input_stats_dict=stats,
    )
    got = sparse_normalizer.params_dict["action"]["scale"].detach().float().cpu().reshape(-1)
    if torch.max(torch.abs(got - scale)).item() != 0:
        raise RuntimeError("r4_10 scale mismatch after pin")
    print(
        f"[shared-normalizer] role=r4_10 sha256={digest[:12]} "
        f"online_vs_file_max|scale|_before_pin={before:.3g} "
        f"δn scale={float(scale[2]):.6g} offset={float(offset[2]):.6g}"
    )
    return sparse_normalizer


def _pin_action_dims(sparse_normalizer, scale, offset, src, digest: str, n: int, role: str):
    """Replace every action dim from an n-d file. Does not change the 10-d pin."""
    if scale.numel() != n or offset.numel() != n:
        raise RuntimeError(f"{role} file action dim {scale.numel()}, expected {n}")
    online = sparse_normalizer.params_dict["action"]["scale"].detach().float().cpu().reshape(-1)
    if online.numel() != n:
        raise RuntimeError(f"{role} online action dim {online.numel()}, expected {n}")
    before = torch.max(torch.abs(online - scale)).item()
    stats = {}
    for key in ("min", "max", "mean", "std"):
        values = src["input_stats"][key].detach().float().cpu().reshape(-1)
        if values.numel() != n:
            raise RuntimeError(f"{role} input_stats[{key}] dim {values.numel()}")
        stats[key] = values.numpy()
    sparse_normalizer["action"] = SingleFieldLinearNormalizer.create_manual(
        scale=scale.numpy(),
        offset=offset.numpy(),
        input_stats_dict=stats,
    )
    got = sparse_normalizer.params_dict["action"]["scale"].detach().float().cpu().reshape(-1)
    if torch.max(torch.abs(got - scale)).item() != 0:
        raise RuntimeError(f"{role} scale mismatch after pin")
    print(
        f"[shared-normalizer] role={role} sha256={digest[:12]} "
        f"online_vs_file_max|scale|_before_pin={before:.3g} "
        f"δn scale={float(scale[2]):.6g} offset={float(offset[2]):.6g}"
    )
    return sparse_normalizer


def apply_shared_action_normalizer(sparse_normalizer, path: str, sha256: str, role: str):
    """Pin a versioned r2/r4 action normalizer.

    role r2: replace all 21 action dims.
    role r4: dims 0:21 from the file, dims 21:27 identity (ΔR).
    role r4_10: replace all 10 dims, including ΔR.
    role r4_heading8: replace all 8 dims (v1, v2, δn, stiffness, sin ψ, cos ψ, a, b).
    role r1: dims 18:21 only (stiffness, gripper, grasp force). Pose dims 0:18
    stay the online r1 fit.
    """
    path = Path(path)
    digest = _sha256_file(path)
    if not sha256 or digest != sha256:
        raise RuntimeError(
            f"action normalizer sha256 {digest} != config {sha256} ({path})"
        )
    with path.open("rb") as f:
        saved = pickle.load(f)
    src = saved.params_dict["action"]
    s = src["scale"].detach().float().cpu().reshape(-1)
    o = src["offset"].detach().float().cpu().reshape(-1)
    if role == "r4_10":
        return _pin_r4_10(sparse_normalizer, s, o, src, digest)
    if role == "r4_heading8":
        return _pin_action_dims(sparse_normalizer, s, o, src, digest, 8, "r4_heading8")
    if s.numel() != 21 or o.numel() != 21:
        raise RuntimeError(f"shared normalizer action dim {s.numel()}, expected 21")
    dst = sparse_normalizer.params_dict["action"]
    sd = dst["scale"].detach().float().cpu().reshape(-1).clone()
    od = dst["offset"].detach().float().cpu().reshape(-1).clone()
    if role == "r1":
        if sd.numel() != 21:
            raise RuntimeError(f"r1 action dim {sd.numel()}, expected 21")
        before = torch.max(torch.abs(sd[18:21] - s[18:21])).item()
        sd[18:21] = s[18:21]
        od[18:21] = o[18:21]
    elif role == "r2":
        if sd.numel() != 21:
            raise RuntimeError(f"r2 action dim {sd.numel()}, expected 21")
        before = torch.max(torch.abs(sd - s)).item()
        sd = s.clone()
        od = o.clone()
    elif role == "r4":
        if sd.numel() != 27:
            raise RuntimeError(f"r4 action dim {sd.numel()}, expected 27")
        before = torch.max(torch.abs(sd[:21] - s)).item()
        sd[:21] = s
        od[:21] = o
        sd[21:] = 1.0
        od[21:] = 0.0
    else:
        raise ValueError(f"unknown action_normalizer_role {role}")
    stats = {}
    for key in ("min", "max", "mean", "std"):
        a = dst["input_stats"][key].detach().float().cpu().reshape(-1).clone()
        b = src["input_stats"][key].detach().float().cpu().reshape(-1)
        if b.numel() != 21:
            raise RuntimeError(f"shared input_stats[{key}] dim {b.numel()}")
        if role == "r1":
            a[18:21] = b[18:21]
        elif role == "r2":
            a = b.clone()
        else:
            a[:21] = b
        stats[key] = a.numpy()
    sparse_normalizer["action"] = SingleFieldLinearNormalizer.create_manual(
        scale=sd.numpy(),
        offset=od.numpy(),
        input_stats_dict=stats,
    )
    got_s = sparse_normalizer.params_dict["action"]["scale"].detach().float().cpu().reshape(-1)
    got_o = sparse_normalizer.params_dict["action"]["offset"].detach().float().cpu().reshape(-1)
    if role == "r4":
        if not torch.equal(got_s[21:], torch.ones(6)) or not torch.equal(got_o[21:], torch.zeros(6)):
            raise RuntimeError("ΔR dims 21:27 are not identity after pin")
        if torch.max(torch.abs(got_s[:21] - s)).item() != 0:
            raise RuntimeError("r4 dims 0:21 scale mismatch after pin")
    print(
        f"[shared-normalizer] role={role} sha256={digest[:12]} "
        f"online_vs_file_max|scale|_before_pin={before:.3g} "
        f"δn scale={float(s[2]):.6g} offset={float(o[2]):.6g}"
    )
    return sparse_normalizer


R1REL_NORMALIZER_KEYS = (
    "action",
    "robot0_eef_pos",
    "robot0_eef_rot_axis_angle",
)


def apply_r1rel_normalizer(sparse_normalizer, path: str, sha256: str):
    """Pin the relative-action r1 normalizer (action + relative pose obs).

    Relative xyz/rot6d stats are not the absolute fixture-frame fit. Wrench and
    mold_geom stay the online fit: the wrench adjoint is unchanged, and mold
    geom is not a TCP-relative pose.
    """
    path = Path(path)
    digest = _sha256_file(path)
    if not sha256 or digest != sha256:
        raise RuntimeError(
            f"action normalizer sha256 {digest} != config {sha256} ({path})"
        )
    with path.open("rb") as f:
        saved = pickle.load(f)
    for key in R1REL_NORMALIZER_KEYS:
        if key not in saved.params_dict:
            raise RuntimeError(f"r1rel normalizer missing key {key}")
        before = 0.0
        if key in sparse_normalizer.params_dict:
            a = sparse_normalizer.params_dict[key]["scale"].detach().float().cpu().reshape(-1)
            b = saved.params_dict[key]["scale"].detach().float().cpu().reshape(-1)
            before = torch.max(torch.abs(a - b)).item()
        sparse_normalizer[key] = saved[key]
        print(
            f"[r1rel-normalizer] key={key} sha256={digest[:12]} "
            f"online_vs_file_max|scale|={before:.3g}"
        )
    return sparse_normalizer


class UmiFTDatasetOctNorm(UmiFTDataset):
    """r1 or r2 with the versioned October action normalizer."""

    def __init__(
        self,
        shape_meta: dict,
        dataset_path: str,
        action_normalizer_path: str,
        action_normalizer_sha256: str,
        action_normalizer_role: str,
        pose_jump_flag_path: str | None = None,
        **kwargs,
    ):
        if action_normalizer_role not in ("r1", "r2", "r1rel"):
            raise ValueError(action_normalizer_role)
        self._an_path = action_normalizer_path
        self._an_sha = action_normalizer_sha256
        self._an_role = action_normalizer_role
        self._pose_jump_flag_path = pose_jump_flag_path
        super().__init__(shape_meta=shape_meta, dataset_path=dataset_path, **kwargs)
        self._pose_jump_flags = (
            load_flags(pose_jump_flag_path) if pose_jump_flag_path else None
        )
        self._pose_jump_stats = {}
        if self._pose_jump_flags is not None:
            self._pose_jump_stats = log_pose_jump_mask(
                self, self._pose_jump_flags, "train"
            )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        torch_data = super().__getitem__(idx)
        if self._pose_jump_flags is None:
            return torch_data
        epi_id, rgb_id = self.sampler.indices[idx]
        act = torch_data["action"]["sparse"]
        H, D = int(act.shape[0]), int(act.shape[1])
        w = loss_weight_for_query(
            self, self._pose_jump_flags, int(epi_id), int(rgb_id), H, D
        )
        torch_data["action_loss_weight"] = {"sparse": torch.from_numpy(w)}
        return torch_data

    def get_validation_dataset(self):
        val_set = super().get_validation_dataset()
        if self._pose_jump_flags is not None:
            log_pose_jump_mask(val_set, self._pose_jump_flags, "val")
        return val_set

    def get_normalizer(self, **kwargs):
        sparse, dense = super().get_normalizer(**kwargs)
        if self._an_role == "r1rel":
            apply_r1rel_normalizer(sparse, self._an_path, self._an_sha)
        else:
            apply_shared_action_normalizer(
                sparse, self._an_path, self._an_sha, self._an_role
            )
        return sparse, dense


class UmiFTDatasetOctR4(UmiFTDatasetR4):
    """r4 chunks and ΔR loss mask, with the October shared normalizer."""

    def __init__(
        self,
        shape_meta: dict,
        dataset_path: str,
        action_normalizer_path: str,
        action_normalizer_sha256: str,
        **kwargs,
    ):
        self._an_path = action_normalizer_path
        self._an_sha = action_normalizer_sha256
        super().__init__(
            shape_meta=shape_meta,
            dataset_path=dataset_path,
            r2_action_normalizer_path=None,
            **kwargs,
        )

    def get_normalizer(self, **kwargs):
        sparse, dense = UmiFTDataset.get_normalizer(self, **kwargs)
        role = "r4_10" if self.action_type == "r4_10" else "r4"
        apply_shared_action_normalizer(sparse, self._an_path, self._an_sha, role)
        return sparse, dense
