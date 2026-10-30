"""
Model construction and LoRA adapter state helpers.

Only the trainable adapter state is ever exchanged or saved: the LoRA factors on
the LLM plus the S1/S2 projections (PEFT ``modules_to_save``). The frozen base
model and ViTs are loaded locally by every party.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
import torch.nn as nn
from torch.nn.modules.module import _IncompatibleKeys

from rs_internvl import DEFAULT_BASE_MODEL

DEFAULT_MODEL_NAME_OR_PATH = DEFAULT_BASE_MODEL
DEFAULT_LORA_R = 8


def create_rs_internvl_model(
    model_name_or_path: str = DEFAULT_MODEL_NAME_OR_PATH,
    lora_rank: int = DEFAULT_LORA_R,
    device: str | torch.device | None = None,
    torch_dtype: torch.dtype | None = None,
):
    """Build RS-InternVL (InternVL3 + S1/S2 ViT branches) wrapped with PEFT LoRA."""
    from rs_internvl import RSInternVL

    return RSInternVL.from_pretrained(
        model_name_or_path=model_name_or_path,
        lora_rank=lora_rank,
        torch_dtype=torch_dtype,
        device=device,
    )


def strip_model_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Remove the ``model.`` prefix NVFlare adds to every parameter name."""
    return {key[6:] if key.startswith("model.") else key: value for key, value in state_dict.items()}


def get_adapter_state_dict(model) -> dict[str, torch.Tensor]:
    """Trainable adapter state (LoRA factors + S1/S2 projections) as CPU tensors."""
    from peft import get_peft_model_state_dict

    adapter_state = get_peft_model_state_dict(model)
    return {key: value.detach().cpu().contiguous() for key, value in adapter_state.items()}


def apply_adapter_state(model, adapter_state: dict[str, torch.Tensor]) -> None:
    """Load adapter weights into a PEFT model."""
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(model, strip_model_prefix(adapter_state))


def infer_uniform_lora_rank_from_state_dict(adapter_state: dict[str, Any]) -> int:
    """Return the LoRA rank shared by all A/B factors (raises if ranks differ)."""
    ranks = set()
    for key, value in adapter_state.items():
        if ".lora_A." in key:
            ranks.add(int(value.shape[0]))
        elif ".lora_B." in key:
            ranks.add(int(value.shape[1]))

    if not ranks:
        raise ValueError("No LoRA A/B tensors found in adapter state dict.")
    if len(ranks) != 1:
        raise ValueError(f"Expected a uniform LoRA rank in adapter state dict, found {sorted(ranks)}.")
    return next(iter(ranks))


class VLMLoRAModel(nn.Module):
    """Server-side model for NVFlare that exposes only the adapter weights.

    The server builds the same RS-InternVL model as the clients, so the round-0
    global adapter has exactly the key names the clients upload and the
    aggregator's strict key check passes.
    """

    def __init__(self, model_name_or_path: str = DEFAULT_MODEL_NAME_OR_PATH, lora_rank: int = DEFAULT_LORA_R):
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.lora_rank = lora_rank
        self.model = create_rs_internvl_model(model_name_or_path=model_name_or_path, lora_rank=lora_rank)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False, **kwargs):
        adapter_state = get_adapter_state_dict(self.model)
        if destination is None:
            destination = OrderedDict()
        for key, value in adapter_state.items():
            destination[prefix + "model." + key] = value if keep_vars else value.detach()
        return destination

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        adapter_state = strip_model_prefix(state_dict)
        if not adapter_state:
            if strict:
                raise RuntimeError("No LoRA adapter keys found in provided state_dict.")
            return _IncompatibleKeys([], list(state_dict.keys()))

        apply_adapter_state(self.model, adapter_state)
        return _IncompatibleKeys([], [])
