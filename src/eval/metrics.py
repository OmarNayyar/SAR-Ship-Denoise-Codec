from __future__ import annotations
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch


def to_np01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    a01, b01 = to_np01(a), to_np01(b)
    return float(peak_signal_noise_ratio(a01, b01, data_range=1.0))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    a01, b01 = to_np01(a), to_np01(b)
    return float(structural_similarity(a01, b01, data_range=1.0))

#############################################################
# Torch-friendly wrappers (CPU)
#############################################################

def psnr_batch_torch(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.detach().cpu().numpy()
    t = target.detach().cpu().numpy()
    vals = [psnr(p[i, 0], t[i, 0]) for i in range(p.shape[0])]
    return float(np.mean(vals))

def ssim_batch_torch(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.detach().cpu().numpy()
    t = target.detach().cpu().numpy()
    vals = [ssim(p[i, 0], t[i, 0]) for i in range(p.shape[0])]
    return float(np.mean(vals))