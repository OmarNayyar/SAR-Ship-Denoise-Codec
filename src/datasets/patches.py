#############################################################
# datasets/patches.py
# Patch extraction + caching + Noise2Noise dataset utilities
#############################################################

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.config.experiment_config import CorruptConfig, MaskConfig


#############################################################
# Image Loading
#############################################################

def load_grayscale_tensor_01(img_path: Path) -> torch.Tensor:
    """Load an image as grayscale float tensor in [0,1], shape [1,H,W]."""
    img = Image.open(img_path).convert("L")
    arr = np.array(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).unsqueeze(0)  # [1,H,W]
    return t


#############################################################
# Patch Sampling
#############################################################

def _sample_patch_coords(
    rng: np.random.Generator,
    h: int,
    w: int,
    patch_size: int
) -> Tuple[int, int]:
    """Random top-left coordinate for a patch."""
    if h < patch_size or w < patch_size:
        raise ValueError(f"Image too small for patch: {(h,w)} vs patch={patch_size}")
    y = int(rng.integers(0, h - patch_size + 1))
    x = int(rng.integers(0, w - patch_size + 1))
    return y, x


def build_patch_tensor_from_images(
    image_paths: List[Path],
    num_patches: int,
    patch_size: int,
    seed: int,
    max_images: Optional[int] = None,
) -> torch.Tensor:
    """Build a tensor of random patches: [N,1,P,P] in [0,1].

    Notes:
    - Deterministic given (image_paths order, seed, num_patches, patch_size).
    - Samples images uniformly at random, then samples a random patch in that image.
    - CPU-friendly.
    """
    if len(image_paths) == 0:
        raise ValueError("No image paths provided.")

    rng = np.random.default_rng(int(seed))

    if max_images is not None:
        # Deterministic subset for laptop-friendly experiments
        image_paths = image_paths[: int(max_images)]
        if len(image_paths) == 0:
            raise ValueError("max_images reduced image list to empty.")

    patches: List[torch.Tensor] = []

    # Cache loaded images in-memory for speed (still reasonable on 32GB RAM if capped)
    # If you set max_images to ~500, you'll be fine.
    loaded: List[torch.Tensor] = []
    for p in image_paths:
        loaded.append(load_grayscale_tensor_01(p))

    for _ in range(int(num_patches)):
        img_idx = int(rng.integers(0, len(loaded)))
        img_t = loaded[img_idx]  # [1,H,W]
        _, h, w = img_t.shape
        y, x = _sample_patch_coords(rng, h, w, patch_size)
        patch = img_t[:, y:y + patch_size, x:x + patch_size]  # [1,P,P]
        patches.append(patch)

    out = torch.stack(patches, dim=0).contiguous()  # [N,1,P,P]
    return out


#############################################################
# Patch Cache
#############################################################

@dataclass(frozen=True)
class PatchCacheConfig:
    split_name: str            # e.g., "train", "val"
    patch_size: int
    num_patches: int
    seed: int
    max_images: Optional[int] = None


def patch_cache_path(cfg: PatchCacheConfig, cache_dir: Path) -> Path:
    """Deterministic cache path."""
    mi = "all" if cfg.max_images is None else str(cfg.max_images)
    name = f"{cfg.split_name}_p{cfg.patch_size}_n{cfg.num_patches}_seed{cfg.seed}_max{mi}.pt"
    return cache_dir / name


def get_or_build_patches(
    image_paths: List[Path],
    cfg: PatchCacheConfig,
    cache_dir: Path = Path("data/processed/patch_cache"),
) -> torch.Tensor:
    """Load patches from cache if exists, otherwise build and save."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = patch_cache_path(cfg, cache_dir)

    if out_path.exists():
        patches = torch.load(out_path, map_location="cpu")
        return patches

    patches = build_patch_tensor_from_images(
        image_paths=image_paths,
        num_patches=cfg.num_patches,
        patch_size=cfg.patch_size,
        seed=cfg.seed,
        max_images=cfg.max_images,
    )
    torch.save(patches, out_path)
    return patches


#############################################################
# Noise2Noise Corruption
#############################################################

def corrupt_sar_intensity_like(
    clean: torch.Tensor,
    rng: np.random.Generator,
    cfg: CorruptConfig
) -> torch.Tensor:
    """Apply independent synthetic corruption to a clean-proxy patch.

    clean: Tensor [1,H,W] in [0,1]
    returns: Tensor [1,H,W] in [0,1]
    """
    add = torch.tensor(
        rng.normal(loc=0.0, scale=cfg.add_sigma, size=clean.shape),
        dtype=clean.dtype
    )
    mult = torch.tensor(
        rng.normal(loc=0.0, scale=cfg.mult_sigma, size=clean.shape),
        dtype=clean.dtype
    )
    x = clean * (1.0 + mult) + add
    x = torch.clamp(x, cfg.clip_min, cfg.clip_max)
    return x


#############################################################
# Noise2Noise Dataset
#############################################################

class Noise2NoisePatchDataset(Dataset):
    """Returns two independent corruptions (A,B) of the same clean-proxy patch.

    Output dict keys:
      xA: [1,H,W]
      xB: [1,H,W]
      xClean: [1,H,W]
    """

    def __init__(
        self,
        clean_patches: torch.Tensor,
        seed: int,
        corrupt_cfg: Optional[CorruptConfig] = None
    ) -> None:
        if clean_patches.ndim != 4:
            raise ValueError(f"Expected clean_patches [N,1,H,W], got {clean_patches.shape}")
        self.clean_patches = clean_patches
        self.seed = int(seed)
        self.cfg = corrupt_cfg or CorruptConfig()

    def __len__(self) -> int:
        return int(self.clean_patches.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        clean = self.clean_patches[idx]  # [1,H,W]

        rng_a = np.random.default_rng(self.seed + idx * 2 + 0)
        rng_b = np.random.default_rng(self.seed + idx * 2 + 1)

        xA = corrupt_sar_intensity_like(clean, rng_a, self.cfg)
        xB = corrupt_sar_intensity_like(clean, rng_b, self.cfg)

        return {"xA": xA, "xB": xB, "xClean": clean}

#############################################################
# MERLIN-inspired Masked Self-Supervision
#############################################################

def make_pixel_mask(
    h: int,
    w: int,
    rng: np.random.Generator,
    p: float
) -> torch.Tensor:
    """Binary mask [1,H,W] with 1.0 meaning 'masked'."""
    m = rng.random((h, w)) < float(p)
    return torch.from_numpy(m.astype(np.float32)).unsqueeze(0)


def make_block_mask(
    h: int,
    w: int,
    rng: np.random.Generator,
    block_size: int,
    num_blocks: int
) -> torch.Tensor:
    """Binary block mask [1,H,W] with 1.0 meaning 'masked'."""
    bs = int(block_size)
    nb = int(num_blocks)
    if bs <= 0:
        raise ValueError("block_size must be > 0")
    if nb <= 0:
        raise ValueError("num_blocks must be > 0")

    m = np.zeros((h, w), dtype=np.float32)

    max_y = max(0, h - bs)
    max_x = max(0, w - bs)

    for _ in range(nb):
        y = int(rng.integers(0, max_y + 1))
        x = int(rng.integers(0, max_x + 1))
        m[y:y + bs, x:x + bs] = 1.0

    return torch.from_numpy(m).unsqueeze(0)


def apply_mask_replace(
    x: torch.Tensor,
    mask: torch.Tensor,
    rng: np.random.Generator,
    replace: str,
    noise_sigma: float
) -> torch.Tensor:
    """Return x_masked where mask==1 locations are replaced."""
    if x.shape != mask.shape:
        raise ValueError(f"x and mask must have same shape, got {x.shape} vs {mask.shape}")

    if replace == "zero":
        repl = torch.zeros_like(x)
    elif replace == "mean":
        repl = torch.full_like(x, float(x.mean().item()))
    elif replace == "noise":
        # Use a noisy perturbation of the current masked region so the model sees
        # a plausible local structure without preserving exact pixel identity.
        n = rng.normal(loc=0.0, scale=float(noise_sigma), size=tuple(x.shape))
        repl = x + torch.from_numpy(n.astype(np.float32)).to(dtype=x.dtype)
        repl = torch.clamp(repl, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown replace strategy: {replace}")

    x_masked = x * (1.0 - mask) + repl * mask
    x_masked = torch.clamp(x_masked, 0.0, 1.0)
    return x_masked


class MerlinMaskedPatchDataset(Dataset):
    """Masked self-supervision dataset.

    For each cleanProxy patch:
      cleanProxy -> corruption -> A (target for self-supervision)
      mask M sampled deterministically per idx
      input: A_masked (masked pixels replaced)
      target: A (original corrupted, unmasked)
      plus cleanProxy for eval against cleanProxy (fairness with Day 2)

    Output dict keys:
      xIn: [1,H,W]   (A_masked)
      xTgt: [1,H,W]  (A)
      mask: [1,H,W]  (1 means masked)
      xClean: [1,H,W] (cleanProxy)
    """

    def __init__(
        self,
        clean_patches: torch.Tensor,
        seed: int,
        corrupt_cfg: Optional[CorruptConfig] = None,
        mask_cfg: Optional[MaskConfig] = None
    ) -> None:
        if clean_patches.ndim != 4:
            raise ValueError(f"Expected clean_patches [N,1,H,W], got {clean_patches.shape}")
        self.clean_patches = clean_patches
        self.seed = int(seed)
        self.corrupt_cfg = corrupt_cfg or CorruptConfig()
        self.mask_cfg = mask_cfg or MaskConfig()

    def __len__(self) -> int:
        return int(self.clean_patches.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        clean = self.clean_patches[idx]  # [1,H,W]
        _, h, w = clean.shape

        # Deterministic corruption rng and deterministic mask rng
        rng_corr = np.random.default_rng(self.seed + idx * 3 + 0)
        rng_mask = np.random.default_rng(self.seed + idx * 3 + 1)
        rng_repl = np.random.default_rng(self.seed + idx * 3 + 2)

        xA = corrupt_sar_intensity_like(clean, rng_corr, self.corrupt_cfg)  # target for self-supervision

        mc = self.mask_cfg
        if mc.mode == "pixel":
            m = make_pixel_mask(h=h, w=w, rng=rng_mask, p=mc.p)
        elif mc.mode == "block":
            m = make_block_mask(h=h, w=w, rng=rng_mask, block_size=mc.block_size, num_blocks=mc.num_blocks)
        else:
            raise ValueError(f"Unknown mask mode: {mc.mode}")

        xIn = apply_mask_replace(
            x=xA,
            mask=m,
            rng=rng_repl,
            replace=mc.replace,
            noise_sigma=mc.noise_sigma
        )

        return {"xIn": xIn, "xTgt": xA, "mask": m, "xClean": clean}
