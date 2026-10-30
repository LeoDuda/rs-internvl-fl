"""
Per-round checkpointing for the federated LoRA pipeline.

The stock NVFlare FedAvg controller already persists the global model after
every round (overwriting ``FL_global_model.pt``). This module extends that with:

- versioned per-round checkpoints ``FL_global_model_round-<NNN>.pt``,
- a ``round_state.json`` manifest recording the last completed round,
- resume support: seed a restarted job from the latest (or an explicit)
  per-round checkpoint via ``source_ckpt_file_full_name``.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any

import torch

from nvflare.app_common.app_constant import AppConstants, DefaultCheckpointFileName
from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

ROUND_STATE_FILE = "round_state.json"
LATEST_CHECKPOINT = "FL_global_model_latest.pt"


def load_round_state(checkpoint_dir: str) -> dict[str, Any]:
    path = os.path.join(checkpoint_dir, ROUND_STATE_FILE)
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_round_state(checkpoint_dir: str, state: dict[str, Any]) -> None:
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, ROUND_STATE_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def latest_checkpoint_path(checkpoint_dir: str) -> str | None:
    """Return the path of the highest-completed per-round checkpoint, if any."""
    if not os.path.isdir(checkpoint_dir):
        return None
    candidates = []
    for name in os.listdir(checkpoint_dir):
        if name.startswith("FL_global_model_round-") and name.endswith(".pt"):
            candidates.append(os.path.join(checkpoint_dir, name))
    if not candidates:
        return None
    return max(candidates, key=lambda p: int(os.path.basename(p).split("-")[-1].split(".")[0]))


class VersionedPTFileModelPersistor(PTFileModelPersistor):
    """PT persistor that also writes a versioned checkpoint + manifest each round.

    Parameters
    ----------
    checkpoint_dir :
        Shared-filesystem directory for versioned checkpoints and the manifest.
    base_round :
        Absolute round offset added to the job-local round number so checkpoint
        filenames stay unique when resuming.
    global_model_file_name :
        Base checkpoint name written in the server app dir (default kept).
    """

    def __init__(
        self,
        *,
        checkpoint_dir: str,
        base_round: int = 0,
        model: Any = None,
        global_model_file_name: str = DefaultCheckpointFileName.GLOBAL_MODEL,
        best_global_model_file_name: str = DefaultCheckpointFileName.BEST_GLOBAL_MODEL,
        source_ckpt_file_full_name: str | None = None,
        load_weights_only: bool = True,
        allow_numpy_conversion: bool = True,
        exclude_vars: str | None = None,
        filter_id: str | None = None,
    ):
        super().__init__(
            exclude_vars=exclude_vars,
            model=model,
            global_model_file_name=global_model_file_name,
            best_global_model_file_name=best_global_model_file_name,
            source_ckpt_file_full_name=source_ckpt_file_full_name,
            filter_id=filter_id,
            load_weights_only=load_weights_only,
            allow_numpy_conversion=allow_numpy_conversion,
        )
        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        self.base_round = max(0, int(base_round))

    def save_model(self, ml, fl_ctx) -> None:
        super().save_model(ml, fl_ctx)  # writes the base FL_global_model.pt too

        round_num = self.base_round + int(fl_ctx.get_prop(AppConstants.CURRENT_ROUND, 0) or 0)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        save_dict = self._get_persistence_manager(fl_ctx).to_persistence_dict()
        versioned_path = os.path.join(self.checkpoint_dir, f"FL_global_model_round-{round_num:03d}.pt")
        torch.save(save_dict, versioned_path)
        shutil.copy(versioned_path, os.path.join(self.checkpoint_dir, LATEST_CHECKPOINT))

        state = {
            "last_completed_round": round_num,
            "checkpoint": os.path.basename(versioned_path),
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        save_round_state(self.checkpoint_dir, state)
        self.logger.info(f"Versioned checkpoint written to {versioned_path} (round_state={state})")
