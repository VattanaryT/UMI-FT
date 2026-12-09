"""EMA step 0 copies the live weights. A restored step must not."""

import copy

import torch
from torch import nn

from diffusion_policy.model.diffusion.ema_model import EMAModel


def _pair():
    live = nn.Linear(2, 2, bias=False)
    averaged = copy.deepcopy(live)
    with torch.no_grad():
        averaged.weight.fill_(1.0)
        live.weight.zero_()
    return live, averaged


def _ema(averaged):
    # Same warmup as train_umift_workspace.yaml.
    return EMAModel(
        averaged,
        update_after_step=0,
        inv_gamma=1.0,
        power=0.75,
        min_value=0.0,
        max_value=0.9999,
    )


def test_step_zero_replaces_the_average():
    live, averaged = _pair()
    ema = _ema(averaged)
    assert ema.optimization_step == 0
    ema.step(live)
    assert torch.allclose(ema.averaged_model.weight, live.weight)


def test_restored_step_keeps_the_average():
    live, averaged = _pair()
    ema = _ema(averaged)
    ema.optimization_step = 10000
    ema.step(live)
    weight = ema.averaged_model.weight
    assert torch.allclose(weight, torch.ones_like(weight), atol=0.02)
    assert not torch.allclose(weight, live.weight)
    assert ema.optimization_step == 10001
