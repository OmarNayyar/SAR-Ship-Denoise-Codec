from __future__ import annotations

import numpy as np
import torch

from src.config.experiment_config import CorruptConfig, MaskConfig
from src.datasets.patches import (
    apply_mask_replace,
    corrupt_sar_intensity_like,
    make_block_mask,
    make_pixel_mask,
)
from src.infer.preprocess import denormalize_tensor, normalize_tensor


#############################################################
# Model Execution
#############################################################

@torch.no_grad()
def run_model_on_patch(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    was_batched = x.ndim == 4
    batch = normalize_tensor(x if was_batched else x.unsqueeze(0))
    pred = model(batch).clamp(0.0, 1.0)
    pred = denormalize_tensor(pred)
    return pred if was_batched else pred.squeeze(0)


#############################################################
# Deterministic Eval Corruption
#############################################################

def build_a_eval(
    clean: torch.Tensor,
    idx: int,
    corrupt_cfg: CorruptConfig | None = None,
    seed: int = 9999,
) -> torch.Tensor:
    cfg = corrupt_cfg or CorruptConfig()
    rng = np.random.default_rng(int(seed) + int(idx))
    return corrupt_sar_intensity_like(clean.cpu(), rng, cfg)


def build_a_eval_masked(
    a_eval: torch.Tensor,
    idx: int,
    mask_cfg: MaskConfig | None = None,
    seed: int = 4242,
) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = mask_cfg or MaskConfig()
    _, height, width = a_eval.shape

    rng_mask = np.random.default_rng(int(seed) + int(idx) * 3 + 1)
    rng_repl = np.random.default_rng(int(seed) + int(idx) * 3 + 2)

    if cfg.mode == "pixel":
        mask = make_pixel_mask(height, width, rng_mask, p=cfg.p)
    elif cfg.mode == "block":
        mask = make_block_mask(height, width, rng_mask, block_size=cfg.block_size, num_blocks=cfg.num_blocks)
    else:
        raise ValueError(f"Unsupported mask mode: {cfg.mode}")

    masked = apply_mask_replace(
        x=a_eval,
        mask=mask,
        rng=rng_repl,
        replace=cfg.replace,
        noise_sigma=cfg.noise_sigma,
    )
    return masked, mask
