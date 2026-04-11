from __future__ import annotations

#############################################################
# Bootstrap
#############################################################

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st
import torch
from PIL import Image

from src.config.experiment_config import CorruptConfig, MaskConfig
from src.eval.metrics import psnr_batch_torch, ssim_batch_torch
from src.infer.load_model import checkpoint_mask_config, load_checkpoint_payload, load_unet_from_checkpoint
from src.infer.predict import build_a_eval, build_a_eval_masked, run_model_on_patch
from src.infer.preprocess import to_tensor_gray
from src.train.trainer import find_patch_cache, load_patch_cache
from src.utils.hrsid_samples import load_ship_crop, rank_ship_samples, ship_sample_note


#############################################################
# Constants
#############################################################

BEST_METHODS = ("baseline", "n2n", "merlinmask")


#############################################################
# Cached Loaders
#############################################################

@st.cache_resource(show_spinner=False)
def cached_model(ckpt_path: str) -> torch.nn.Module:
    return load_unet_from_checkpoint(ckpt_path, device="cpu")


@st.cache_data(show_spinner=False)
def cached_patches(cache_path: str) -> torch.Tensor:
    return load_patch_cache(cache_path)


@st.cache_data(show_spinner=False)
def raw_jpg_paths() -> list[str]:
    images_dir = REPO_ROOT / "data" / "raw" / "HRSID_JPG" / "JPEGImages"
    if not images_dir.exists():
        return []
    return sorted(str(path) for path in images_dir.glob("*.jpg"))


@st.cache_data(show_spinner=False)
def ranked_ship_samples(limit: int = 64, min_area: float = 50_000.0) -> list:
    try:
        return rank_ship_samples(REPO_ROOT, limit=limit, min_area=min_area, unique_images=True)
    except FileNotFoundError:
        return []


#############################################################
# Checkpoint Discovery
#############################################################

def best_checkpoint_path(method: str) -> Path:
    return REPO_ROOT / "checkpoints" / "best" / f"{method}_best.pt"


def checkpoint_patch_size(ckpt_path: Path) -> int:
    payload = load_checkpoint_payload(ckpt_path, device="cpu")
    train_cfg = payload.get("train_config") or payload.get("cfg") or {}
    patch = train_cfg.get("patch") or train_cfg.get("patch_size") or train_cfg.get("PATCH")
    if patch:
        return int(patch)
    name = ckpt_path.as_posix()
    if "_p192_" in name or "patch192" in name:
        return 192
    return 128


def checkpoint_method(ckpt_path: Path) -> str:
    lower = ckpt_path.as_posix().lower()
    if "merlinmask" in lower or "merlin" in lower:
        return "merlinmask"
    if "n2n" in lower or "noise2noise" in lower:
        return "n2n"
    return "baseline"


def display_label(ckpt_path: Path) -> str:
    if ckpt_path.parent.name == "best":
        return ckpt_path.stem
    return f"{ckpt_path.parent.name} / {ckpt_path.name}"


def merlin_mask_defaults(ckpt_path: Path | None) -> MaskConfig:
    if ckpt_path is None or not ckpt_path.exists():
        return MaskConfig()
    return checkpoint_mask_config(ckpt_path, device="cpu") or MaskConfig()


def discover_checkpoint_options() -> list[tuple[str, Path]]:
    options: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    for method in BEST_METHODS:
        best_path = best_checkpoint_path(method)
        if best_path.exists():
            resolved = best_path.resolve()
            options.append((display_label(best_path), best_path))
            seen.add(resolved)

    for path in sorted((REPO_ROOT / "checkpoints").rglob("*.pt")):
        resolved = path.resolve()
        if resolved in seen:
            continue
        options.append((display_label(path), path))
        seen.add(resolved)

    return options


def single_model_default_index(options: list[tuple[str, Path]]) -> int:
    baseline_best = best_checkpoint_path("baseline")
    for idx, (_, path) in enumerate(options):
        if path.resolve() == baseline_best.resolve():
            return idx
    return 0


#############################################################
# Sample Builders
#############################################################

def clean_from_val_index(sample_id: int, patch_size: int) -> tuple[torch.Tensor, str]:
    cache_path = find_patch_cache("val", patch_size, REPO_ROOT / "data/processed/patch_cache")
    patches = cached_patches(str(cache_path))
    idx = int(sample_id) % int(patches.shape[0])
    return patches[idx], f"val cache sample #{idx} from {cache_path.relative_to(REPO_ROOT).as_posix()}"


def random_clean_from_raw(seed: int, sample_cursor: int, patch_size: int) -> tuple[torch.Tensor, str]:
    paths = raw_jpg_paths()
    if not paths:
        raise FileNotFoundError("No JPG files found under data/raw/HRSID_JPG/JPEGImages.")

    generator = torch.Generator().manual_seed(seed + sample_cursor)
    img_idx = int(torch.randint(low=0, high=len(paths), size=(1,), generator=generator).item())
    img_path = Path(paths[img_idx])
    img = Image.open(img_path).convert("L")

    crop_size = min(512, img.width, img.height)
    left = max((img.width - crop_size) // 2, 0)
    top = max((img.height - crop_size) // 2, 0)
    crop = img.crop((left, top, left + crop_size, top + crop_size)).resize((patch_size, patch_size))
    return to_tensor_gray(crop), f"raw JPG center crop from {img_path.relative_to(REPO_ROOT).as_posix()}"


def clean_from_ship_candidate(sample_id: int, patch_size: int) -> tuple[torch.Tensor, str]:
    samples = ranked_ship_samples()
    if not samples:
        raise FileNotFoundError("No HRSID annotation-guided ship crops are available.")
    idx = int(sample_id) % int(len(samples))
    sample = samples[idx]
    crop = load_ship_crop(REPO_ROOT, sample=sample, patch_size=patch_size, context_scale=1.10, min_crop_size=192)
    return to_tensor_gray(crop), ship_sample_note(sample)


#############################################################
# Rendering
#############################################################

def image_for_display(x: torch.Tensor) -> torch.Tensor:
    return x.detach().cpu().squeeze().clamp(0.0, 1.0)


def residual_for_display(pred: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    residual = pred.detach().cpu().squeeze() - clean.detach().cpu().squeeze()
    residual = torch.clamp(residual / 0.5, -1.0, 1.0)
    return (residual + 1.0) * 0.5


def metric_text(pred: torch.Tensor, clean: torch.Tensor) -> str:
    psnr_value = psnr_batch_torch(pred.unsqueeze(0), clean.unsqueeze(0))
    ssim_value = ssim_batch_torch(pred.unsqueeze(0), clean.unsqueeze(0))
    return f"PSNR {psnr_value:.2f} | SSIM {ssim_value:.3f}"


#############################################################
# App
#############################################################

def main() -> None:
    st.set_page_config(page_title="SAR Denoiser Comparison", layout="wide")
    st.title("SAR Ship Denoiser Comparison")
    st.caption("CPU-friendly visual comparison for baseline, Noise2Noise, and MERLIN-style masked denoisers.")

    options = discover_checkpoint_options()
    if not options:
        st.error("No checkpoints found under checkpoints/. Train the models first.")
        return

    preset_options = {
        "Light": CorruptConfig(add_sigma=0.01, mult_sigma=0.10),
        "Default": CorruptConfig(add_sigma=0.02, mult_sigma=0.20),
        "Strong": CorruptConfig(add_sigma=0.04, mult_sigma=0.30),
    }

    st.session_state.setdefault("sample_cursor", 0)

    with st.sidebar:
        compare_all = st.toggle("Compare all 3", value=True)
        selected_index = single_model_default_index(options)
        selected_path = options[selected_index][1]
        merlin_best_path = best_checkpoint_path("merlinmask")
        merlin_defaults = merlin_mask_defaults(merlin_best_path)

        if not compare_all:
            selected_label = st.selectbox(
                "Checkpoint",
                options,
                index=selected_index,
                format_func=lambda item: item[0],
            )
            selected_path = selected_label[1]
            if checkpoint_method(selected_path) == "merlinmask":
                merlin_defaults = merlin_mask_defaults(selected_path)

        preset_name = st.selectbox("Corruption preset", list(preset_options.keys()), index=1)
        seed = int(st.number_input("Seed", min_value=0, value=1337, step=1))
        fixed_sample_id = int(st.number_input("Fixed sample id", min_value=0, value=0, step=1))

        has_raw = bool(raw_jpg_paths())
        has_ship_focus = bool(ranked_ship_samples())
        source_options = ["Fixed val patch"]
        if has_raw:
            source_options.append("Random raw JPG crop")
        if has_ship_focus:
            source_options.append("Ship-focused raw crop")
        source_index = source_options.index("Ship-focused raw crop") if "Ship-focused raw crop" in source_options else 0
        source_mode = st.radio(
            "Sample source",
            source_options,
            index=source_index,
        )

        mask_mode = st.selectbox(
            "MERLIN mask mode",
            ["pixel", "block"],
            index=["pixel", "block"].index(merlin_defaults.mode),
        )
        mask_p = st.slider("MERLIN mask p", min_value=0.01, max_value=0.25, value=float(merlin_defaults.p), step=0.01)
        block_size = st.slider(
            "MERLIN block size",
            min_value=2,
            max_value=32,
            value=int(merlin_defaults.block_size),
            step=2,
        )
        num_blocks = st.slider(
            "MERLIN num blocks",
            min_value=1,
            max_value=32,
            value=int(merlin_defaults.num_blocks),
            step=1,
        )
        replace = st.selectbox(
            "MERLIN replace",
            ["mean", "zero", "noise"],
            index=["mean", "zero", "noise"].index(merlin_defaults.replace),
        )

        st.caption(
            f"MERLIN preview defaults follow checkpoint config: "
            f"`{merlin_defaults.mode}`, `replace={merlin_defaults.replace}`, "
            f"`block={merlin_defaults.block_size}`, `blocks={merlin_defaults.num_blocks}`"
        )

        if st.button("Next random raw crop", width='stretch'):
            st.session_state["sample_cursor"] += 1

    sample_cursor = int(st.session_state["sample_cursor"])

    if compare_all:
        model_paths = {method: best_checkpoint_path(method) for method in BEST_METHODS}
        missing = [method for method, path in model_paths.items() if not path.exists()]
        if missing:
            st.error(f"Missing best checkpoints for: {', '.join(missing)}")
            return
        patch_size = checkpoint_patch_size(model_paths["baseline"])
    else:
        model_paths = {checkpoint_method(selected_path): selected_path}
        patch_size = checkpoint_patch_size(selected_path)

    if source_mode == "Fixed val patch":
        clean, sample_note = clean_from_val_index(fixed_sample_id, patch_size)
        sample_token = fixed_sample_id
    elif source_mode == "Ship-focused raw crop":
        clean, sample_note = clean_from_ship_candidate(fixed_sample_id, patch_size)
        sample_token = fixed_sample_id
    else:
        clean, sample_note = random_clean_from_raw(seed, sample_cursor, patch_size)
        sample_token = sample_cursor

    corrupt_cfg = preset_options[preset_name]
    mask_cfg = MaskConfig(
        mode=mask_mode,
        p=float(mask_p),
        block_size=int(block_size),
        num_blocks=int(num_blocks),
        replace=replace,
        noise_sigma=merlin_defaults.noise_sigma,
    )
    a_eval = build_a_eval(clean, idx=sample_token, corrupt_cfg=corrupt_cfg, seed=seed + 9999)
    a_eval_masked, mask = build_a_eval_masked(a_eval, idx=sample_token, mask_cfg=mask_cfg, seed=seed + 4242)

    st.markdown(
        f"**Sample:** `{sample_note}`  \n"
        f"**Patch size:** `{patch_size}`  \n"
        f"**Corruption preset:** `{preset_name}`"
    )

    if compare_all:
        baseline_pred = run_model_on_patch(cached_model(str(model_paths["baseline"])), a_eval)
        n2n_pred = run_model_on_patch(cached_model(str(model_paths["n2n"])), a_eval)
        merlin_pred = run_model_on_patch(cached_model(str(model_paths["merlinmask"])), a_eval_masked)

        cols = st.columns(7)
        columns = [
            ("cleanProxy", image_for_display(clean), ""),
            ("A_eval", image_for_display(a_eval), ""),
            ("mask", image_for_display(mask), ""),
            ("A_eval_masked", image_for_display(a_eval_masked), ""),
            ("baseline_best", image_for_display(baseline_pred), metric_text(baseline_pred, clean)),
            ("n2n_best", image_for_display(n2n_pred), metric_text(n2n_pred, clean)),
            ("merlinmask_best", image_for_display(merlin_pred), metric_text(merlin_pred, clean)),
        ]
    else:
        method = checkpoint_method(selected_path)
        model = cached_model(str(selected_path))
        model_input = a_eval_masked if method == "merlinmask" else a_eval
        pred = run_model_on_patch(model, model_input)

        cols = st.columns(6)
        columns = [
            ("cleanProxy", image_for_display(clean), ""),
            ("A_eval", image_for_display(a_eval), ""),
            ("mask", image_for_display(mask if method == "merlinmask" else torch.zeros_like(mask)), ""),
            ("A_eval_masked", image_for_display(a_eval_masked if method == "merlinmask" else a_eval), ""),
            (display_label(selected_path), image_for_display(pred), metric_text(pred, clean)),
            ("residual", residual_for_display(pred, clean), ""),
        ]

        st.caption(f"Loaded checkpoint: {selected_path.relative_to(REPO_ROOT).as_posix()}")

    for col, (title, image, metrics) in zip(cols, columns):
        with col:
            st.markdown(f"**{title}**")
            if metrics:
                st.caption(metrics)
            st.image(image.numpy(), width='stretch', clamp=True)


#############################################################
# Entrypoint
#############################################################

if __name__ == "__main__":
    main()
