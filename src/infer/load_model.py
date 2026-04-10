from __future__ import annotations

from pathlib import Path

import torch

from src.models.unet import SmallUNet


#############################################################
# Checkpoint Parsing
#############################################################

def _extract_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state", "model", "state_dict"):
            value = payload.get(key)
            if isinstance(value, dict):
                return value
        if payload and all(isinstance(value, torch.Tensor) for value in payload.values()):
            return payload
    raise ValueError("Unsupported checkpoint format. Expected a dict with model weights.")


#############################################################
# Public Loader
#############################################################

def load_unet_from_checkpoint(ckpt_path: str | Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    checkpoint = torch.load(Path(ckpt_path), map_location=device)
    model = SmallUNet(base=32)
    model.load_state_dict(_extract_state_dict(checkpoint), strict=True)
    model = model.to(device)
    model.eval()
    return model
