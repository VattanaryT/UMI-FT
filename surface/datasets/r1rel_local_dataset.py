"""r1rel dataset whose positions are in the rate-limited field frame.

Subclasses the filtered r1rel dataset and replaces only the sample conversion.
The validation split builds a new sampler; this class arms that sampler too.
"""

from __future__ import annotations

import numpy as np
import zarr

from surface.datasets.fixb_r1rel_dataset import UmiFTDatasetR1RelFiltered, V35_LONG_DT
from surface.datasets.r1rel_local_convert import (
    action_local,
    obs_local,
    reset_query_carry,
    robot_index_at_rgb,
    set_query_carry,
)


def _arm(sampler) -> None:
    sampler.obs_to_obs_sample = obs_local
    sampler.action_to_action_sample = action_local


def recovery_weight(horizon: int) -> np.ndarray:
    """Raised cosine, 0 at step 0 and 1 at the last step.

    The action offset is ``delta * (1 - s(k))``: step 0 stays with the shifted
    state, and the last step is back on the demo t2.
    """
    if horizon < 2:
        return np.zeros(horizon, dtype=np.float64)
    step = np.arange(horizon, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(np.pi * step / (horizon - 1)))


def draw_lateral_offset(rng, prob: float, offset_m: float) -> float:
    """One draw from ``rng``. Uniform in ±offset_m with probability ``prob``."""
    if prob <= 0.0 or offset_m <= 0.0:
        return 0.0
    if float(rng.random()) >= float(prob):
        return 0.0
    return float(rng.uniform(-float(offset_m), float(offset_m)))


def lateral_recovery(action, eef_pos, delta: float) -> None:
    """Shift carry-frame t2 by ``delta``. Targets start there and return to the demo.

    ``eef_pos`` and action columns 1 and 10 are meters in the carry frame, relative
    to the query TCP (``r1rel_local_convert.rebase_eef_pos`` / ``local_action``).
    Column 1 of the carry rotation is t2.
    """
    remain = 1.0 - recovery_weight(int(action.shape[0]))
    shift = remain * float(delta)
    if hasattr(action, "detach"):
        import torch

        shift = torch.as_tensor(shift, dtype=action.dtype, device=action.device)
    action[:, 1] = action[:, 1] - shift
    action[:, 10] = action[:, 10] - shift
    eef_pos[:, 1] = eef_pos[:, 1] - float(delta)


class UmiFTDatasetR1RelLocal(UmiFTDatasetR1RelFiltered):
    """October r1rel, positions in ``mold_R_follow_0`` at the query robot index."""

    def __init__(
        self,
        shape_meta: dict,
        dataset_path: str,
        lateral_offset_m: float = 0.0,
        lateral_offset_prob: float = 0.0,
        long_dt_mask_path: str = V35_LONG_DT,
        exclusion_stats_path: str | None = None,
        **kwargs,
    ):
        self.lateral_offset_m = float(lateral_offset_m)
        self.lateral_offset_prob = float(lateral_offset_prob)
        self._aug_seed = 42
        self._rng = None
        # October r1rel stops at episode 49. v4 continues past that.
        self._max_episode = 10**6
        super().__init__(
            shape_meta=shape_meta,
            dataset_path=dataset_path,
            long_dt_mask_path=long_dt_mask_path,
            exclusion_stats_path=exclusion_stats_path,
            **kwargs,
        )
        root = zarr.open(dataset_path, "r")
        self._carry = {}
        for key in root["data"].keys():
            epi = int(key.split("_")[-1])
            self._carry[epi] = np.asarray(root["data"][key]["mold_R_follow_0"], dtype=np.float64).reshape(-1, 3, 3)
        _arm(self.sampler)

    def _R_at(self, epi_id: int, rgb_id: int) -> np.ndarray:
        epi = f"episode_{int(epi_id)}"
        obs = self.replay_buffer["data"][epi]["obs"]
        index = robot_index_at_rgb(obs["rgb_time_stamps_0"], obs["robot_time_stamps_0"], int(rgb_id))
        frames = self._carry[int(epi_id)]
        if index < 0 or index >= len(frames):
            raise IndexError(f"{epi} robot index {index} outside mold_R_follow_0 {len(frames)}")
        return frames[index]

    def _worker_rng(self):
        """One RNG per worker. ``WorkerInfo.seed`` is stable across runs; no pid.

        ``num_workers=0`` has no worker info, so the configured seed is used.
        Each call advances the RNG, so a later epoch draws a new offset.
        """
        if self._rng is None:
            seed = self._aug_seed
            try:
                import torch.utils.data as data

                info = data.get_worker_info()
                if info is not None:
                    seed = int(info.seed)
            except ImportError:
                pass
            self._rng = np.random.default_rng(seed)
        return self._rng

    def __getitem__(self, idx: int):
        epi_id, rgb_id = self.sampler.indices[idx]
        token = set_query_carry(self._R_at(int(epi_id), int(rgb_id)))
        try:
            sample = super().__getitem__(idx)
        finally:
            reset_query_carry(token)
        delta = 0.0
        if self.lateral_offset_prob > 0.0 and self.lateral_offset_m > 0.0:
            delta = draw_lateral_offset(
                self._worker_rng(), self.lateral_offset_prob, self.lateral_offset_m
            )
        if delta != 0.0:
            lateral_recovery(
                sample["action"]["sparse"],
                sample["obs"]["sparse"]["robot0_eef_pos"],
                delta,
            )
        return sample

    def get_validation_dataset(self):
        val_set = super().get_validation_dataset()
        val_set._carry = self._carry
        val_set.lateral_offset_prob = 0.0
        val_set._rng = None
        _arm(val_set.sampler)
        return val_set
