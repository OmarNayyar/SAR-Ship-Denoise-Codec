from __future__ import annotations

import numpy as np
import torch
from PIL import Image


#############################################################
# Tensor Conversion
#############################################################

def to_tensor_gray(img_pil: Image.Image) -> torch.Tensor:
    arr = np.asarray(img_pil.convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


#############################################################
# Normalization
#############################################################

def normalize_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.float().clamp(0.0, 1.0)


def denormalize_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.float().clamp(0.0, 1.0)


def normalize(x: torch.Tensor) -> torch.Tensor:
    return normalize_tensor(x)


def denormalize(x: torch.Tensor) -> torch.Tensor:
    return denormalize_tensor(x)
