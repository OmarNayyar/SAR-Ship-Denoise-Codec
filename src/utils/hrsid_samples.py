from __future__ import annotations

#############################################################
# Imports
#############################################################

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.datasets.hrsid_coco import HRSIDPaths, build_coco_index, load_json, resolve_paths


#############################################################
# Data Structures
#############################################################

@dataclass(frozen=True)
class ShipSample:
    image_id: int
    ann_id: int
    file_name: str
    bbox: tuple[float, float, float, float]
    area: float


#############################################################
# Path Helpers
#############################################################

def hrsid_root(repo_root: str | Path) -> Path:
    return Path(repo_root) / "data" / "raw" / "HRSID_JPG"


def hrsid_annotation_path(repo_root: str | Path) -> Path:
    return hrsid_root(repo_root) / "annotations" / "train_test2017.json"


#############################################################
# Sample Ranking
#############################################################

def rank_ship_samples(
    repo_root: str | Path,
    min_area: float = 0.0,
    limit: int | None = None,
    unique_images: bool = True,
) -> list[ShipSample]:
    root = hrsid_root(repo_root)
    _, ann_dir = resolve_paths(HRSIDPaths(root=root))
    coco = load_json(ann_dir / "train_test2017.json")
    index = build_coco_index(coco)

    ranked: list[ShipSample] = []
    seen_image_ids: set[int] = set()

    annotations = sorted(coco.get("annotations", []), key=lambda ann: float(ann.get("area", 0.0)), reverse=True)
    for ann in annotations:
        image_id = int(ann["image_id"])
        area = float(ann.get("area", 0.0))
        if area < float(min_area):
            continue
        if unique_images and image_id in seen_image_ids:
            continue

        image_meta = index.images.get(image_id)
        if not image_meta:
            continue

        bbox = tuple(float(value) for value in ann["bbox"])
        ranked.append(
            ShipSample(
                image_id=image_id,
                ann_id=int(ann["id"]),
                file_name=str(image_meta["file_name"]),
                bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                area=area,
            )
        )
        seen_image_ids.add(image_id)
        if limit is not None and len(ranked) >= int(limit):
            break

    return ranked


#############################################################
# Crop Builders
#############################################################

def crop_bbox_square(
    image: Image.Image,
    bbox: tuple[float, float, float, float],
    context_scale: float = 1.20,
    min_crop_size: int = 256,
) -> Image.Image:
    x, y, width, height = bbox
    center_x = x + width / 2.0
    center_y = y + height / 2.0
    side = max(width, height) * float(context_scale)
    side = max(side, float(min_crop_size))

    left = int(round(center_x - side / 2.0))
    top = int(round(center_y - side / 2.0))
    right = int(round(center_x + side / 2.0))
    bottom = int(round(center_y + side / 2.0))

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > image.width:
        left -= right - image.width
        right = image.width
    if bottom > image.height:
        top -= bottom - image.height
        bottom = image.height

    left = max(left, 0)
    top = max(top, 0)
    right = min(right, image.width)
    bottom = min(bottom, image.height)
    return image.crop((left, top, right, bottom))


def load_ship_crop(
    repo_root: str | Path,
    sample: ShipSample,
    patch_size: int,
    context_scale: float = 1.20,
    min_crop_size: int = 256,
) -> Image.Image:
    root = hrsid_root(repo_root)
    images_dir, _ = resolve_paths(HRSIDPaths(root=root))
    image_path = images_dir / sample.file_name
    image = Image.open(image_path).convert("L")
    crop = crop_bbox_square(
        image=image,
        bbox=sample.bbox,
        context_scale=context_scale,
        min_crop_size=min_crop_size,
    )
    return crop.resize((int(patch_size), int(patch_size)), Image.Resampling.BILINEAR)


#############################################################
# Display Helpers
#############################################################

def ship_sample_note(sample: ShipSample) -> str:
    return (
        f"ship-focused raw crop #{sample.image_id} ann {sample.ann_id} "
        f"from data/raw/HRSID_JPG/JPEGImages/{sample.file_name}"
    )
