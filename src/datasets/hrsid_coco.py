from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json


@dataclass(frozen=True)
class HRSIDPaths:
    root: Path  # .../data/raw/HRSID_JPG
    images_dirname: str = "JPEGImages"
    ann_dirname: str = "annotations"


@dataclass(frozen=True)
class COCOIndex:
    images: dict[int, dict[str, Any]]
    anns_by_image: dict[int, list[dict[str, Any]]]


def load_json(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_coco_index(coco: dict) -> COCOIndex:
    images = {im["id"]: im for im in coco.get("images", [])}
    anns_by_image: dict[int, list[dict[str, Any]]] = {k: [] for k in images.keys()}
    for ann in coco.get("annotations", []):
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)
    return COCOIndex(images=images, anns_by_image=anns_by_image)


def resolve_paths(paths: HRSIDPaths) -> tuple[Path, Path]:
    images_dir = paths.root / paths.images_dirname
    ann_dir = paths.root / paths.ann_dirname
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images dir: {images_dir}")
    if not ann_dir.exists():
        raise FileNotFoundError(f"Missing annotations dir: {ann_dir}")
    return images_dir, ann_dir