from __future__ import annotations
import os
import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class SeedConfig:
    seed: int = 1337
    deterministic: bool = True


def set_seed(cfg: SeedConfig) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    os.environ["PYTHONHASHSEED"] = str(cfg.seed)

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    if cfg.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

#############################################################
# Compatibility Wrapper
#############################################################

def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Simple wrapper for notebooks that expect seed_everything(seed)."""
    cfg = SeedConfig(seed=int(seed), deterministic=bool(deterministic))
    set_seed(cfg)