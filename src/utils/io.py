from __future__ import annotations

import json
from pathlib import Path
from typing import Any


#############################################################
# Directory Helpers
#############################################################

def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


#############################################################
# JSON Helpers
#############################################################

def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return out_path


def load_json(path: str | Path) -> dict[str, Any]:
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
