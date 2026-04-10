from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
import shutil
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config.experiment_config import CorruptConfig, MaskConfig, TrainConfig
from src.datasets.patches import (
    apply_mask_replace,
    corrupt_sar_intensity_like,
    make_block_mask,
    make_pixel_mask,
)
from src.eval.metrics import psnr_batch_torch, ssim_batch_torch
from src.utils.io import ensure_dir, save_json


#############################################################
# Artifact Paths
#############################################################

@dataclass(frozen=True)
class RunPaths:
    runs_dir: Path
    checkpoints_dir: Path
    figures_dir: Path
    reports_dir: Path


def prepare_run_paths(run_name: str, repo_root: str | Path) -> RunPaths:
    root = Path(repo_root)
    return RunPaths(
        runs_dir=ensure_dir(root / "runs" / run_name),
        checkpoints_dir=ensure_dir(root / "checkpoints" / run_name),
        figures_dir=ensure_dir(root / "figures" / run_name),
        reports_dir=ensure_dir(root / "reports" / "artifacts" / run_name),
    )


#############################################################
# Cache Helpers
#############################################################

_PATCH_CACHE_RE = re.compile(
    r"^(?P<split>train|val)_p(?P<patch>\d+)_n(?P<count>\d+)_seed(?P<seed>\d+)_max(?P<max>.+)\.pt$"
)


def find_patch_cache(
    split: str,
    patch_size: int,
    cache_dir: str | Path = Path("data/processed/patch_cache"),
) -> Path:
    cache_root = Path(cache_dir)
    matches = sorted(cache_root.glob(f"{split}_p{patch_size}_*.pt"))
    if not matches:
        raise FileNotFoundError(
            f"No cached {split} patches found for patch_size={patch_size} under {cache_root}."
        )
    if len(matches) == 1:
        return matches[0]

    def sort_key(path: Path) -> tuple[int, str]:
        match = _PATCH_CACHE_RE.match(path.name)
        count = int(match.group("count")) if match else -1
        return (count, path.name)

    return sorted(matches, key=sort_key, reverse=True)[0]


def load_patch_cache(path: str | Path) -> torch.Tensor:
    cache = torch.load(Path(path), map_location="cpu")
    if not isinstance(cache, torch.Tensor):
        raise TypeError(f"Expected cached patches tensor at {path}, got {type(cache)!r}.")
    return cache.float().contiguous()


#############################################################
# Training Utilities
#############################################################

def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(param.numel() for param in model.parameters() if param.requires_grad))


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if pred.shape != target.shape or pred.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch for masked loss: pred={pred.shape}, target={target.shape}, mask={mask.shape}"
        )
    denom = torch.clamp(mask.sum(), min=1.0)
    return (((pred - target) ** 2) * mask).sum() / denom


def make_eval_input(
    clean: torch.Tensor,
    idx: int,
    corrupt_cfg: CorruptConfig,
    eval_seed: int = 9999,
) -> torch.Tensor:
    rng = np.random.default_rng(int(eval_seed) + int(idx))
    return corrupt_sar_intensity_like(clean.cpu(), rng, corrupt_cfg)


def make_eval_masked_input(
    clean: torch.Tensor,
    idx: int,
    corrupt_cfg: CorruptConfig,
    mask_cfg: MaskConfig,
    eval_seed: int = 9999,
    mask_seed: int = 4242,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a_eval = make_eval_input(clean=clean, idx=idx, corrupt_cfg=corrupt_cfg, eval_seed=eval_seed)
    _, height, width = a_eval.shape

    rng_mask = np.random.default_rng(int(mask_seed) + int(idx) * 3 + 1)
    rng_repl = np.random.default_rng(int(mask_seed) + int(idx) * 3 + 2)

    if mask_cfg.mode == "pixel":
        mask = make_pixel_mask(height, width, rng_mask, p=mask_cfg.p)
    elif mask_cfg.mode == "block":
        mask = make_block_mask(
            height,
            width,
            rng_mask,
            block_size=mask_cfg.block_size,
            num_blocks=mask_cfg.num_blocks,
        )
    else:
        raise ValueError(f"Unsupported mask mode: {mask_cfg.mode}")

    a_eval_masked = apply_mask_replace(
        x=a_eval,
        mask=mask,
        rng=rng_repl,
        replace=mask_cfg.replace,
        noise_sigma=mask_cfg.noise_sigma,
    )
    return a_eval, a_eval_masked, mask


@torch.no_grad()
def validate_against_clean_proxy(
    model: torch.nn.Module,
    val_clean: torch.Tensor,
    batch_size: int,
    device: str | torch.device,
    corrupt_cfg: CorruptConfig,
    mask_cfg: MaskConfig | None = None,
    max_items: int | None = None,
) -> dict[str, float]:
    model.eval()
    device_obj = torch.device(device)

    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_items = 0

    num_items = int(val_clean.shape[0]) if max_items is None else min(int(val_clean.shape[0]), int(max_items))
    start_time = time.perf_counter()

    for start in range(0, num_items, batch_size):
        end = min(start + batch_size, num_items)
        clean_batch = val_clean[start:end].to(device_obj)
        input_batch_list: list[torch.Tensor] = []

        for offset in range(end - start):
            idx = start + offset
            if mask_cfg is None:
                input_batch_list.append(make_eval_input(val_clean[idx], idx=idx, corrupt_cfg=corrupt_cfg))
            else:
                _, a_eval_masked, _ = make_eval_masked_input(
                    clean=val_clean[idx],
                    idx=idx,
                    corrupt_cfg=corrupt_cfg,
                    mask_cfg=mask_cfg,
                )
                input_batch_list.append(a_eval_masked)

        input_batch = torch.stack(input_batch_list, dim=0).to(device_obj)
        pred = model(input_batch).clamp(0.0, 1.0)

        batch_loss = torch.mean((pred - clean_batch) ** 2)
        batch_psnr = psnr_batch_torch(pred, clean_batch)
        batch_ssim = ssim_batch_torch(pred, clean_batch)

        bs = int(clean_batch.shape[0])
        total_loss += float(batch_loss.item()) * bs
        total_psnr += float(batch_psnr) * bs
        total_ssim += float(batch_ssim) * bs
        total_items += bs

    elapsed = time.perf_counter() - start_time
    denom = max(total_items, 1)
    return {
        "val_loss": total_loss / denom,
        "val_psnr": total_psnr / denom,
        "val_ssim": total_ssim / denom,
        "eval_time_s": elapsed,
    }


#############################################################
# Checkpoint Helpers
#############################################################

def save_epoch_checkpoint(
    run_paths: RunPaths,
    run_name: str,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_cfg: TrainConfig,
    corrupt_cfg: CorruptConfig,
    mask_cfg: MaskConfig | None,
    method: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    ckpt_path = run_paths.checkpoints_dir / f"epoch{epoch:02d}.pt"
    payload = {
        "epoch": int(epoch),
        "run_name": run_name,
        "method": method,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "train_config": asdict(train_cfg),
        "corrupt_config": asdict(corrupt_cfg),
        "mask_config": asdict(mask_cfg) if mask_cfg is not None else None,
        "num_params": count_parameters(model),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, ckpt_path)
    return ckpt_path


def write_metrics_artifact(
    run_paths: RunPaths,
    run_name: str,
    method: str,
    train_cfg: TrainConfig,
    corrupt_cfg: CorruptConfig,
    mask_cfg: MaskConfig | None,
    history: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> Path:
    payload = {
        "run_name": run_name,
        "method": method,
        "train_config": asdict(train_cfg),
        "corrupt_config": asdict(corrupt_cfg),
        "mask_config": asdict(mask_cfg) if mask_cfg is not None else None,
        "history": history,
    }
    if extra:
        payload["extra"] = extra
    return save_json(run_paths.reports_dir / "metrics.json", payload)


def save_best_checkpoint(repo_root: str | Path, method: str, ckpt_path: str | Path) -> Path:
    best_dir = ensure_dir(Path(repo_root) / "checkpoints" / "best")
    best_path = best_dir / f"{method}_best.pt"
    shutil.copy2(Path(ckpt_path), best_path)
    return best_path


def write_best_epoch_artifact(run_paths: RunPaths, payload: dict[str, Any]) -> Path:
    return save_json(run_paths.reports_dir / "best_epoch.json", payload)


#############################################################
# Visualization Helpers
#############################################################

def tensor_to_np01(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().squeeze().clamp(0.0, 1.0).numpy()


def residual_to_np01(pred: torch.Tensor, clean: torch.Tensor) -> np.ndarray:
    residual = (pred.detach().cpu().squeeze() - clean.detach().cpu().squeeze()).numpy()
    residual = np.clip(residual / 0.5, -1.0, 1.0)
    return ((residual + 1.0) * 0.5).astype(np.float32)


@torch.no_grad()
def export_qualitative_grid(
    model: torch.nn.Module,
    val_clean: torch.Tensor,
    run_paths: RunPaths,
    device: str | torch.device,
    corrupt_cfg: CorruptConfig,
    mask_cfg: MaskConfig | None = None,
    idxs: list[int] | None = None,
) -> tuple[Path, Path]:
    model.eval()
    device_obj = torch.device(device)
    sample_ids = idxs or [0, 7, 23, 42]
    sample_ids = [idx for idx in sample_ids if 0 <= idx < int(val_clean.shape[0])]
    if not sample_ids:
        raise ValueError("No valid qualitative indices found for export.")

    rows: list[list[np.ndarray]] = []
    residual_rows: list[list[np.ndarray]] = []

    for idx in sample_ids:
        clean = val_clean[idx]
        if mask_cfg is None:
            a_eval = make_eval_input(clean=clean, idx=idx, corrupt_cfg=corrupt_cfg)
            pred = model(a_eval.unsqueeze(0).to(device_obj)).squeeze(0).clamp(0.0, 1.0)
            rows.append([tensor_to_np01(clean), tensor_to_np01(a_eval), tensor_to_np01(pred)])
        else:
            a_eval, a_eval_masked, mask = make_eval_masked_input(
                clean=clean,
                idx=idx,
                corrupt_cfg=corrupt_cfg,
                mask_cfg=mask_cfg,
            )
            pred = model(a_eval_masked.unsqueeze(0).to(device_obj)).squeeze(0).clamp(0.0, 1.0)
            rows.append(
                [
                    tensor_to_np01(clean),
                    tensor_to_np01(a_eval),
                    tensor_to_np01(mask),
                    tensor_to_np01(a_eval_masked),
                    tensor_to_np01(pred),
                ]
            )

        residual_rows.append(
            [
                tensor_to_np01(clean),
                tensor_to_np01(pred),
                residual_to_np01(pred, clean),
            ]
        )

    titles = ["cleanProxy", "A_eval", "pred"] if mask_cfg is None else [
        "cleanProxy",
        "A_eval",
        "mask",
        "A_eval_masked",
        "pred",
    ]
    residual_titles = ["cleanProxy", "pred", "residual_scaled"]

    qual_path = run_paths.figures_dir / "qual_grid.png"
    residual_path = run_paths.figures_dir / "qual_grid_residual.png"

    _save_grid(rows, titles, qual_path, residual=False)
    _save_grid(residual_rows, residual_titles, residual_path, residual=True)
    return qual_path, residual_path


def _save_grid(rows: list[list[np.ndarray]], titles: list[str], out_path: Path, residual: bool) -> None:
    nrows = len(rows)
    ncols = len(titles)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(3.0 * ncols, 3.0 * nrows))

    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)
    if ncols == 1:
        axes = np.expand_dims(axes, axis=1)

    for row_idx in range(nrows):
        for col_idx in range(ncols):
            ax = axes[row_idx, col_idx]
            image = rows[row_idx][col_idx]
            if residual and col_idx == ncols - 1:
                ax.imshow(image, cmap="coolwarm", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(titles[col_idx])

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
