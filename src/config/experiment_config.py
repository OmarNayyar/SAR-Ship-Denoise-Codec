from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


#############################################################
# Train Config
#############################################################

@dataclass(frozen=True)
class TrainConfig:
    seed: int = 1337
    patch: int = 128
    batch: int = 4
    epochs: int = 20
    steps_per_epoch: int = 300
    lr: float = 1e-3
    device: str = "cpu"


#############################################################
# Corruption Config
#############################################################

@dataclass(frozen=True)
class CorruptConfig:
    add_sigma: float = 0.02
    mult_sigma: float = 0.20
    clip_min: float = 0.0
    clip_max: float = 1.0


#############################################################
# Mask Config
#############################################################

@dataclass(frozen=True)
class MaskConfig:
    mode: Literal["pixel", "block"] = "pixel"
    p: float = 0.05
    block_size: int = 8
    num_blocks: int = 16
    replace: Literal["zero", "mean", "noise"] = "mean"
    noise_sigma: float = 0.10
