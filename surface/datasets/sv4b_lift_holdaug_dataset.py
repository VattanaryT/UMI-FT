"""sv4b-lift with hold-start augmentation. Off unless hold_start_prob > 0."""

from __future__ import annotations

import numpy as np

from diffusion_policy.common.sampler_umift import sparse_action_indices_from_rgb_timestamps
from surface.datasets.hold_start_aug import apply_hold_start, draws_augment, label_presses, stroke_start_mask
from surface.datasets.sv4b_lift_dataset import UmiFTDatasetSv4bLift


class UmiFTDatasetSv4bLiftHoldAug(UmiFTDatasetSv4bLift):
    def __init__(self, *args, hold_start_prob: float = 0.0, hold_start_seed: int = 0, **kwargs):
        self._hold_prob = float(hold_start_prob)
        self._hold_seed = int(hold_start_seed)
        if not 0.0 <= self._hold_prob <= 1.0:
            raise ValueError("hold_start_prob must be in [0, 1]")
        super().__init__(*args, **kwargs)
        self._hold_qualify = None
        if self._hold_prob == 0.0:
            print("[hold-start] off", flush=True)
            return
        qualify, n_press, n_stroke = self._hold_mask()
        self._hold_qualify = qualify
        n_aug = sum(
            draws_augment(int(i), self._hold_prob, self._hold_seed)
            for i in np.flatnonzero(qualify)
        )
        unique = {
            (int(epi), int(rgb))
            for flag, (epi, rgb) in zip(qualify, self.sampler.indices)
            if flag
        }
        print(
            f"[hold-start] press {n_press} stroke {n_stroke} "
            f"qualify {int(qualify.sum())} epoch slots, {len(unique)} windows",
            flush=True,
        )
        print(
            f"[hold-start] augmented {n_aug} per epoch at p={self._hold_prob:g}",
            flush=True,
        )

    def _hold_mask(self):
        shape = self.sampler.shape_meta
        horizon = int(shape["sample"]["action"]["sparse"]["horizon"])
        stride = int(shape["sample"]["action"]["sparse"]["down_sample_steps"])
        starts = {}
        qualify = np.zeros(len(self.sampler.indices), dtype=bool)
        n_press = 0
        n_stroke = 0
        for i, (epi, rgb) in enumerate(self.sampler.indices):
            epi = int(epi)
            episode = self.sampler.replay_buffer["data"][f"episode_{epi}"]
            if epi not in starts:
                starts[epi] = stroke_start_mask(np.asarray(episode["action"])[:, 2])
            idx, _ = sparse_action_indices_from_rgb_timestamps(
                action_times=np.asarray(episode["action_time_stamps"]).reshape(-1),
                rgb_times=np.asarray(episode["obs"]["rgb_time_stamps_0"]).reshape(-1),
                rgb_id=int(rgb),
                action_horizon=horizon,
                rgb_frame_stride=stride,
            )
            if idx.size == 0:
                continue
            presses = label_presses(np.asarray(episode["action"])[idx])
            stroke = bool(starts[epi][int(idx[0])])
            qualify[i] = presses or stroke
            n_press += int(presses)
            n_stroke += int(stroke)
        return qualify, n_press, n_stroke

    def __getitem__(self, idx: int):
        data = super().__getitem__(idx)
        # The normalizer pass sets ignore_rgb and must see the real wrench.
        if (
            self._hold_qualify is not None
            and not self.sampler.ignore_rgb_is_applied
            and self._hold_qualify[idx]
            and draws_augment(idx, self._hold_prob, self._hold_seed)
        ):
            apply_hold_start(
                data["obs"]["sparse"],
                np.random.default_rng(self._hold_seed + int(idx)),
            )
        return data

    def get_validation_dataset(self):
        val = super().get_validation_dataset()
        val._hold_prob = 0.0
        val._hold_qualify = None
        return val
