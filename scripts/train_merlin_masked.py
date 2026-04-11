from __future__ import annotations

#############################################################
# Bootstrap
#############################################################

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.config.experiment_config import CorruptConfig, MaskConfig, TrainConfig
from src.datasets.patches import MerlinMaskedPatchDataset
from src.infer.load_model import load_unet_from_checkpoint
from src.models.unet import SmallUNet
from src.train.trainer import (
    count_parameters,
    export_qualitative_grid,
    find_patch_cache,
    load_patch_cache,
    masked_mse_loss,
    prepare_run_paths,
    save_best_checkpoint,
    save_epoch_checkpoint,
    validate_against_clean_proxy,
    write_best_epoch_artifact,
    write_metrics_artifact,
)
from src.utils.run_naming import make_run_id
from src.utils.seed import seed_everything


#############################################################
# CLI
#############################################################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MERLIN-inspired masked denoiser on cached HRSID patches.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--train-cache", type=str, default="")
    parser.add_argument("--val-cache", type=str, default="")
    parser.add_argument("--mask-mode", type=str, default="block", choices=["pixel", "block"])
    parser.add_argument("--mask-p", type=float, default=0.05)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--num-blocks", type=int, default=8)
    parser.add_argument("--replace", type=str, default="noise", choices=["zero", "mean", "noise"])
    parser.add_argument("--noise-sigma", type=float, default=0.10)
    parser.add_argument("--date-str", type=str, default="")
    return parser.parse_args()


def resolve_user_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


#############################################################
# Training
#############################################################

def main() -> None:
    method = "merlinmask"
    args = parse_args()
    train_cfg = TrainConfig(
        seed=args.seed,
        patch=args.patch,
        batch=args.batch,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        lr=args.lr,
        device=args.device,
    )
    corrupt_cfg = CorruptConfig()
    mask_cfg = MaskConfig(
        mode=args.mask_mode,
        p=args.mask_p,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        replace=args.replace,
        noise_sigma=args.noise_sigma,
    )

    run_name = make_run_id(
        method=method,
        patch=train_cfg.patch,
        batch=train_cfg.batch,
        epochs=train_cfg.epochs,
        steps_per_epoch=train_cfg.steps_per_epoch,
        seed=train_cfg.seed,
        date_str=args.date_str or None,
    )

    train_cache = resolve_user_path(args.train_cache) if args.train_cache else find_patch_cache("train", train_cfg.patch, REPO_ROOT / "data/processed/patch_cache")
    val_cache = resolve_user_path(args.val_cache) if args.val_cache else find_patch_cache("val", train_cfg.patch, REPO_ROOT / "data/processed/patch_cache")

    seed_everything(train_cfg.seed)
    train_clean = load_patch_cache(train_cache)
    val_clean = load_patch_cache(val_cache)

    run_paths = prepare_run_paths(run_name, REPO_ROOT)
    writer = SummaryWriter(str(run_paths.runs_dir))

    dataset = MerlinMaskedPatchDataset(
        clean_patches=train_clean,
        seed=train_cfg.seed,
        corrupt_cfg=corrupt_cfg,
        mask_cfg=mask_cfg,
    )
    loader = DataLoader(
        dataset,
        batch_size=train_cfg.batch,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(train_cfg.seed),
    )

    model = SmallUNet(base=32).to(train_cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr)
    params_count = count_parameters(model)
    best_psnr = float("-inf")
    best_checkpoint: Path | None = None

    history: list[dict[str, float]] = []

    for epoch in range(1, train_cfg.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_train_loss = 0.0
        total_items = 0

        iterator = iter(loader)
        progress = tqdm(
            range(train_cfg.steps_per_epoch),
            desc=f"merlin epoch {epoch}",
            leave=False,
            disable=not sys.stdout.isatty() or os.environ.get("TQDM_DISABLE") == "1",
        )
        for _ in progress:
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            x_in = batch["xIn"].to(train_cfg.device)
            x_tgt = batch["xTgt"].to(train_cfg.device)
            mask = batch["mask"].to(train_cfg.device)

            pred = model(x_in)
            loss = masked_mse_loss(pred, x_tgt, mask)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = int(x_in.shape[0])
            total_train_loss += float(loss.item()) * bs
            total_items += bs
            progress.set_postfix(train_loss=f"{(total_train_loss / max(total_items, 1)):.5f}")

        avg_train_loss = total_train_loss / max(total_items, 1)
        val_metrics = validate_against_clean_proxy(
            model=model,
            val_clean=val_clean,
            batch_size=train_cfg.batch,
            device=train_cfg.device,
            corrupt_cfg=corrupt_cfg,
            mask_cfg=mask_cfg,
        )
        epoch_time_s = time.perf_counter() - epoch_start

        checkpoint_path = save_epoch_checkpoint(
            run_paths=run_paths,
            run_name=run_name,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            train_cfg=train_cfg,
            corrupt_cfg=corrupt_cfg,
            mask_cfg=mask_cfg,
            method=method,
            extra={"train_cache": str(train_cache), "val_cache": str(val_cache)},
        )

        record = {
            "epoch": epoch,
            "train_loss": float(avg_train_loss),
            "val_loss": float(val_metrics["val_loss"]),
            "val_psnr": float(val_metrics["val_psnr"]),
            "val_ssim": float(val_metrics["val_ssim"]),
            "epoch_time_s": float(epoch_time_s),
            "params_count": float(params_count),
        }
        history.append(record)
        write_metrics_artifact(
            run_paths=run_paths,
            run_name=run_name,
            method=method,
            train_cfg=train_cfg,
            corrupt_cfg=corrupt_cfg,
            mask_cfg=mask_cfg,
            history=history,
            extra={
                "train_cache": str(train_cache.relative_to(REPO_ROOT)),
                "val_cache": str(val_cache.relative_to(REPO_ROOT)),
            },
        )

        if record["val_psnr"] > best_psnr:
            best_psnr = record["val_psnr"]
            best_checkpoint = save_best_checkpoint(REPO_ROOT, method, checkpoint_path)
            write_best_epoch_artifact(
                run_paths,
                {
                    "run_id": run_name,
                    "method": method,
                    "best_epoch": epoch,
                    "val_loss": record["val_loss"],
                    "val_psnr": record["val_psnr"],
                    "val_ssim": record["val_ssim"],
                    "epoch_time_s": record["epoch_time_s"],
                    "checkpoint_path": str(best_checkpoint.relative_to(REPO_ROOT)),
                },
            )

        writer.add_scalar("train_loss", record["train_loss"], epoch)
        writer.add_scalar("val_loss", record["val_loss"], epoch)
        writer.add_scalar("val_psnr", record["val_psnr"], epoch)
        writer.add_scalar("val_ssim", record["val_ssim"], epoch)
        writer.add_scalar("epoch_time_s", record["epoch_time_s"], epoch)
        writer.add_scalar("params_count", record["params_count"], epoch)

        print(
            f"epoch {epoch:02d} | train_loss={record['train_loss']:.5f} | "
            f"val_loss={record['val_loss']:.5f} | val_psnr={record['val_psnr']:.2f} | "
            f"val_ssim={record['val_ssim']:.3f} | ckpt={checkpoint_path.relative_to(REPO_ROOT)}"
        )

    if best_checkpoint is not None:
        model = load_unet_from_checkpoint(best_checkpoint, device=train_cfg.device)

    qual_path, residual_path = export_qualitative_grid(
        model=model,
        val_clean=val_clean,
        run_paths=run_paths,
        device=train_cfg.device,
        corrupt_cfg=corrupt_cfg,
        mask_cfg=mask_cfg,
    )

    writer.flush()
    writer.close()

    print(f"qual_grid={qual_path.relative_to(REPO_ROOT)}")
    print(f"qual_grid_residual={residual_path.relative_to(REPO_ROOT)}")
    if best_checkpoint is not None:
        print(f"best_checkpoint={best_checkpoint.relative_to(REPO_ROOT)}")


#############################################################
# Entrypoint
#############################################################

if __name__ == "__main__":
    main()
