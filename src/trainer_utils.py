"""
SFTTrainer subclass shared by centralized training and the federated clients.
"""

from __future__ import annotations

import os

import torch
from trl import SFTTrainer


class NaNResilientSFTTrainer(SFTTrainer):
    """SFTTrainer that skips optimizer steps whose gradients are non-finite.

    Some long captioning batches give a finite forward pass but NaN gradients
    (most likely through the randomly initialized S1/S2 projections early in
    training). Gradient clipping cannot repair a NaN, so a single such batch would
    corrupt every weight. This override zeroes the gradients instead, so the step
    leaves the weights unchanged and training continues. Under DDP the all-reduce
    spreads the NaN to every rank, so all ranks skip the same step.

    If the data collator is a ``SensorDataCollator``, the dataset indices and
    answer previews of the offending batch are printed.
    """

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        """Resume the adapter (LoRA + S1/S2 projections) from an HF ``checkpoint-N`` dir.

        Uses the same PEFT state-dict path as evaluation instead of HF's generic
        ``PeftModel.load_adapter`` (which does not know the RS-InternVL wrapper).
        Optimizer, scheduler, RNG and trainer state are still restored by HF.
        Fails loudly on any unexpected key.
        """
        from peft import set_peft_model_state_dict

        target = model if model is not None else self.model
        target = getattr(target, "module", target)
        st_path = os.path.join(resume_from_checkpoint, "adapter_model.safetensors")
        bin_path = os.path.join(resume_from_checkpoint, "adapter_model.bin")
        if os.path.isfile(st_path):
            from safetensors.torch import load_file
            state = load_file(st_path, device="cpu")
        elif os.path.isfile(bin_path):
            state = torch.load(bin_path, map_location="cpu", weights_only=True)
        else:
            return super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        result = set_peft_model_state_dict(target, state)
        unexpected = list(getattr(result, "unexpected_keys", []) or [])
        if unexpected:
            raise RuntimeError(
                f"[resume] {len(unexpected)} unexpected keys loading {resume_from_checkpoint}, "
                f"e.g. {unexpected[:3]} -- checkpoint does not match this model; refusing to continue."
            )
        print(f"[resume] loaded {len(state)} adapter tensors from {resume_from_checkpoint}", flush=True)

    def _clip_grad_norm(self, model):
        bad = [
            (name, p.grad)
            for name, p in model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        if not bad:
            return super()._clip_grad_norm(model)

        self._nan_skipped = getattr(self, "_nan_skipped", 0) + 1
        details = ", ".join(f"{n}(nonfinite={int((~torch.isfinite(g)).sum().item())})" for n, g in bad[:5])
        if len(bad) > 5:
            details += ", ..."
        step = getattr(getattr(self, "state", None), "global_step", "?")
        info = f" step={step} params=[{details}] total_bad={len(bad)}"
        current = getattr(getattr(self, "data_collator", None), "current_batch", None)
        if current:
            info += (f" | current_batch_indices={list(current.get('idxs', []))} "
                     f"answers={list(current.get('answers', []))}")
        print(f"[skip-step #{self._nan_skipped}] non-finite grads -> zeroing & skipping{info}", flush=True)
        model.zero_grad(set_to_none=True)
        return torch.tensor(0.0)
