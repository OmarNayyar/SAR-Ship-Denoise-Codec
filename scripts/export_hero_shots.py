from __future__ import annotations

#############################################################
# Bootstrap
#############################################################

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


#############################################################
# Imports
#############################################################

import argparse
from datetime import date

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config.experiment_config import CorruptConfig, MaskConfig
from src.eval.metrics import psnr_batch_torch, ssim_batch_torch
from src.infer.load_model import checkpoint_mask_config, load_unet_from_checkpoint
from src.infer.predict import build_a_eval, build_a_eval_masked, run_model_on_patch
from src.infer.preprocess import to_tensor_gray
from src.utils.hrsid_samples import load_ship_crop, rank_ship_samples
from src.utils.io import ensure_dir, save_json


#############################################################
# Figure Helpers
#############################################################

def tensor_image(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().squeeze().clamp(0.0, 1.0).numpy()


def metric_block(pred: torch.Tensor, clean: torch.Tensor) -> str:
    pred_batch = pred.unsqueeze(0)
    clean_batch = clean.unsqueeze(0)
    return (
        f"PSNR {psnr_batch_torch(pred_batch, clean_batch):.2f}\n"
        f"SSIM {ssim_batch_torch(pred_batch, clean_batch):.3f}"
    )


def mask_summary(mask_cfg: MaskConfig) -> str:
    if mask_cfg.mode == "block":
        return (
            f"MERLIN input uses masked A_eval "
            f"(block mask, size={mask_cfg.block_size}, blocks={mask_cfg.num_blocks}, "
            f"replace={mask_cfg.replace}, sigma={mask_cfg.noise_sigma:.2f})."
        )
    return (
        f"MERLIN input uses masked A_eval "
        f"(pixel mask, p={mask_cfg.p:.2f}, replace={mask_cfg.replace}, sigma={mask_cfg.noise_sigma:.2f})."
    )


def render_panel(
    out_path: Path,
    title: str,
    clean: torch.Tensor,
    a_eval: torch.Tensor,
    mask_cfg: MaskConfig,
    baseline_pred: torch.Tensor,
    n2n_pred: torch.Tensor,
    merlin_pred: torch.Tensor,
) -> None:
    cols = [
        ("raw crop", tensor_image(clean), ""),
        ("A_eval", tensor_image(a_eval), ""),
        ("baseline", tensor_image(baseline_pred), metric_block(baseline_pred, clean)),
        ("n2n", tensor_image(n2n_pred), metric_block(n2n_pred, clean)),
        ("merlin", tensor_image(merlin_pred), metric_block(merlin_pred, clean)),
    ]

    fig, axes = plt.subplots(1, len(cols), figsize=(17.5, 4.2))
    for ax, (name, image, metrics) in zip(axes, cols):
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(name, fontsize=14, pad=10)
        if metrics:
            ax.set_xlabel(metrics, fontsize=10, labelpad=12)
        ax.axis("off")

    fig.suptitle(title, fontsize=16, y=0.96)
    fig.text(
        0.5,
        0.02,
        mask_summary(mask_cfg),
        ha="center",
        fontsize=10,
    )
    plt.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def render_compare_all_panel(
    out_path: Path,
    title: str,
    clean: torch.Tensor,
    a_eval: torch.Tensor,
    mask: torch.Tensor,
    a_eval_masked: torch.Tensor,
    mask_cfg: MaskConfig,
    baseline_pred: torch.Tensor,
    n2n_pred: torch.Tensor,
    merlin_pred: torch.Tensor,
) -> None:
    cols = [
        ("cleanProxy", tensor_image(clean), ""),
        ("A_eval", tensor_image(a_eval), ""),
        ("mask", tensor_image(mask), ""),
        ("A_eval_masked", tensor_image(a_eval_masked), ""),
        ("baseline_best", tensor_image(baseline_pred), metric_block(baseline_pred, clean)),
        ("n2n_best", tensor_image(n2n_pred), metric_block(n2n_pred, clean)),
        ("merlinmask_best", tensor_image(merlin_pred), metric_block(merlin_pred, clean)),
    ]

    fig, axes = plt.subplots(1, len(cols), figsize=(24.5, 4.8))
    for ax, (name, image, metrics) in zip(axes, cols):
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(name, fontsize=14, pad=10)
        if metrics:
            ax.set_xlabel(metrics, fontsize=10, labelpad=12)
        ax.axis("off")

    fig.suptitle(title, fontsize=16, y=0.97)
    fig.text(0.5, 0.02, mask_summary(mask_cfg), ha="center", fontsize=10)
    plt.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


#############################################################
# Main
#############################################################

def main() -> None:
    parser = argparse.ArgumentParser(description="Export ship-focused comparison panels for README and social media.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of ship-focused hero panels to export.")
    parser.add_argument("--patch", type=int, default=128, help="Inference patch size.")
    parser.add_argument("--seed", type=int, default=1337, help="Deterministic seed for corruption builders.")
    parser.add_argument("--date-str", type=str, default="", help="Override output date prefix as YYYYMMDD.")
    parser.add_argument("--min-area", type=float, default=50_000.0, help="Minimum annotation area to consider.")
    parser.add_argument("--context-scale", type=float, default=1.10, help="BBox expansion factor for raw crops.")
    parser.add_argument("--min-crop-size", type=int, default=192, help="Minimum square crop size before resize.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "screenshots" / "hero",
        help="Directory for exported hero PNGs and metadata.",
    )
    parser.add_argument(
        "--compare-dir",
        type=Path,
        default=REPO_ROOT / "screenshots" / "streamlit",
        help="Directory for exported compare-all panels that mirror the demo layout.",
    )
    args = parser.parse_args()

    out_dir = ensure_dir(args.out_dir)
    compare_dir = ensure_dir(args.compare_dir)
    run_date = args.date_str or date.today().strftime("%Y%m%d")

    baseline = load_unet_from_checkpoint(REPO_ROOT / "checkpoints" / "best" / "baseline_best.pt", device="cpu")
    n2n = load_unet_from_checkpoint(REPO_ROOT / "checkpoints" / "best" / "n2n_best.pt", device="cpu")
    merlin_ckpt = REPO_ROOT / "checkpoints" / "best" / "merlinmask_best.pt"
    merlin = load_unet_from_checkpoint(merlin_ckpt, device="cpu")

    corrupt_cfg = CorruptConfig(add_sigma=0.02, mult_sigma=0.20)
    mask_cfg = checkpoint_mask_config(merlin_ckpt, device="cpu") or MaskConfig()
    samples = rank_ship_samples(
        repo_root=REPO_ROOT,
        min_area=float(args.min_area),
        limit=int(args.top_k),
        unique_images=True,
    )
    if not samples:
        raise FileNotFoundError("No ship-focused HRSID samples found for hero export.")

    manifest: list[dict[str, object]] = []

    for idx, sample in enumerate(samples):
        crop = load_ship_crop(
            repo_root=REPO_ROOT,
            sample=sample,
            patch_size=int(args.patch),
            context_scale=float(args.context_scale),
            min_crop_size=int(args.min_crop_size),
        )
        clean = to_tensor_gray(crop)
        a_eval = build_a_eval(clean, idx=idx, corrupt_cfg=corrupt_cfg, seed=int(args.seed) + 9999)
        a_eval_masked, mask = build_a_eval_masked(a_eval, idx=idx, mask_cfg=mask_cfg, seed=int(args.seed) + 4242)

        baseline_pred = run_model_on_patch(baseline, a_eval)
        n2n_pred = run_model_on_patch(n2n, a_eval)
        merlin_pred = run_model_on_patch(merlin, a_eval_masked)

        stem = Path(sample.file_name).stem
        out_path = out_dir / f"{run_date}_hero_ship_{idx + 1:02d}_{stem}.png"
        compare_path = compare_dir / f"{run_date}_streamlit_ship_focus_compare_all_id{idx:02d}_{stem}.png"
        title = f"{stem} | image {sample.image_id} | ann {sample.ann_id}"
        render_panel(
            out_path=out_path,
            title=title,
            clean=clean,
            a_eval=a_eval,
            mask_cfg=mask_cfg,
            baseline_pred=baseline_pred,
            n2n_pred=n2n_pred,
            merlin_pred=merlin_pred,
        )
        render_compare_all_panel(
            out_path=compare_path,
            title=title,
            clean=clean,
            a_eval=a_eval,
            mask=mask,
            a_eval_masked=a_eval_masked,
            mask_cfg=mask_cfg,
            baseline_pred=baseline_pred,
            n2n_pred=n2n_pred,
            merlin_pred=merlin_pred,
        )

        manifest.append(
            {
                "rank": idx + 1,
                "image_id": sample.image_id,
                "ann_id": sample.ann_id,
                "file_name": sample.file_name,
                "bbox": list(sample.bbox),
                "area": sample.area,
                "panel_path": out_path.relative_to(REPO_ROOT).as_posix(),
                "compare_panel_path": compare_path.relative_to(REPO_ROOT).as_posix(),
            }
        )

    save_json(out_dir / "hero_manifest.json", {"samples": manifest})
    print(f"Saved {len(manifest)} hero panels to {out_dir.relative_to(REPO_ROOT).as_posix()}")


#############################################################
# Entrypoint
#############################################################

if __name__ == "__main__":
    main()
