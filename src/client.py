# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
NVFlare client for federated RS-InternVL LoRA fine-tuning (launched by ``job.py``).

Each client loads its own partition of BigEarthNet.txt (e.g. a set of countries),
receives the global adapter every round, trains on one disjoint slice of its data
and sends the updated adapter (LoRA factors + S1/S2 projections) back. Over
``--total_rounds`` rounds every local sample is seen exactly once, which matches
the one-epoch centralized baseline.

Adapted from the NVFlare MedGemma LoRA example.
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import math
import os
import random
import shutil
import signal
import sys
import threading
import time
from typing import Any

import torch
from ben_data_utils import StreamingRecordDataset, selftest_sensor_inputs, wrap_as_hf_dataset
from data_loader import create_ben_dataset
from eval_utils import SCORE_MODES, evaluate_task_accuracy, summarize_eval
from lora_utils import build_uniform_lora_rank_map, truncate_global_bank_for_site
from model import DEFAULT_MODEL_NAME_OR_PATH, apply_adapter_state, create_rs_internvl_model, get_adapter_state_dict
from rs_internvl import SensorDataCollator
from trainer_utils import NaNResilientSFTTrainer
from transformers import AutoProcessor, TrainerCallback, set_seed
from trl import SFTConfig

import nvflare.client as flare
from nvflare.apis.fl_constant import FLMetaKey


def params_size_mb(params) -> float:
    if not params:
        return 0.0
    nbytes = 0
    for value in params.values():
        if isinstance(value, torch.Tensor):
            nbytes += value.numel() * value.element_size()
        elif hasattr(value, "nbytes"):
            nbytes += value.nbytes
    return nbytes / (1024.0 * 1024.0)


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_WATCHDOG_LOCK = threading.Lock()
_phase = "starting"
_last_progress = 0.0
_stall_timeout = 900.0
_wait_timeout = 2700.0


def _touch_progress() -> None:
    """Mark that the client made forward progress (resets the stall timer)."""
    global _last_progress
    with _WATCHDOG_LOCK:
        _last_progress = time.monotonic()


def _set_phase(phase: str) -> None:
    """Switch the watchdog phase and reset the stall timer.

    - "loading"/"working": the client must make progress within ``stall_timeout``.
    - "waiting": the client is blocked on the server (next model); only a much
      larger ``wait_timeout`` applies, so a slow-but-alive server never kills it.
    """
    global _phase, _last_progress
    with _WATCHDOG_LOCK:
        _phase = phase
        _last_progress = time.monotonic()


def _start_watchdog(stall_timeout: float, wait_timeout: float) -> None:
    """Crash the client (os._exit) if it stalls, so a hung client never blocks
    the federated round forever. The server sees a dead client and aborts the
    job, which the per-round checkpoint machinery then resumes cleanly."""
    global _stall_timeout, _wait_timeout
    _stall_timeout = stall_timeout
    _wait_timeout = wait_timeout
    _set_phase("loading")

    def _watch() -> None:
        while True:
            time.sleep(30)
            with _WATCHDOG_LOCK:
                idle_for = time.monotonic() - _last_progress
                phase = _phase
            timeout = _stall_timeout if phase in ("loading", "working") else _wait_timeout
            if idle_for > timeout:
                print(
                    f"[watchdog] FATAL: phase='{phase}' made no progress for {idle_for:.0f}s "
                    f"(>{timeout:.0f}s). Killing client so the federated round can be aborted.",
                    flush=True,
                )
                os._exit(1)

    threading.Thread(target=_watch, daemon=True).start()


class _ProgressCallback(TrainerCallback):
    """Touch the stall timer on every training log so a dataloader/IO stall
    inside ``trainer.train()`` is detected, not just a whole-round stall."""

    def on_log(self, args, state, control, **kwargs):
        _touch_progress()


METRICS_CSV_COLUMNS = [
    "round", "client", "train_loss", "eval_loss",
    "acc_overall", "acc_binary", "acc_mcq", "acc_captioning", "acc_bounding_box",
    "n_binary", "n_mcq", "n_captioning", "n_bounding_box",
    "eval_runtime_sec", "num_examples", "lora_rank",
]


def append_metrics_csv(metrics_csv: str, row: dict[str, Any], client_name: str) -> None:
    """Append one per-round metrics row to the client CSV, writing the header on first use."""
    if metrics_csv is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(metrics_csv)) or ".", exist_ok=True)
    new_file = not os.path.isfile(metrics_csv)
    row = {k: row.get(k) for k in METRICS_CSV_COLUMNS}
    row["client"] = client_name
    with open(metrics_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def _load_client_split(args) -> tuple[StreamingRecordDataset, StreamingRecordDataset]:
    """Build this client's lazy train/validation datasets from the GeoTIFFs.

    Annotations come from the HF Hub (or ``--hf_path``); images are read patch by
    patch with rasterio from ``--s1_dir``/``--s2_dir``, nothing is written to disk.
    ``--filter_column``/``--filter_values`` select this client's non-IID partition
    (e.g. its assigned countries).
    """
    # Resolve the training split filter. The 'bench' split is the held-out,
    # paper-comparable eval set and MUST never be trained on (mirrors the
    # hard-error guard in train_centralized.py). Default to train+validation.
    raw_splits = getattr(args, "splits", "train,validation")
    splits = [s.strip() for s in raw_splits.split(",") if s.strip()]
    if not splits:
        splits = ["train", "validation"]
    if "bench" in splits:
        raise ValueError(
            "The 'bench' split is the held-out benchmark and must NEVER be used for "
            "training. Remove 'bench' from --splits."
        )

    filter_values = None
    if args.filter_values:
        filter_values = [v.strip() for v in args.filter_values.split(",") if v.strip()]
    if args.filter_column and not filter_values:
        raise ValueError("--filter_values is required when --filter_column is set.")

    task_types = [args.task] if args.task else None
    ds = create_ben_dataset(
        s1_dir=args.s1_dir,
        s2_dir=args.s2_dir,
        debug_size=0,
        img_size=args.img_size,
        auto_download=False,
        seed=args.seed,
        hf_path=args.hf_path,
        filter_column=args.filter_column,
        filter_values=filter_values,
        s2_bands=args.s2_bands,
        types=task_types,
        splits=splits,
    )
    if len(ds) == 0:
        raise ValueError(
            f"No samples match filter_column={args.filter_column} filter_values={filter_values} "
            f"splits={splits}."
        )

    selftest_sensor_inputs(ds, seed=args.seed)

    indices = list(range(len(ds)))
    random.Random(args.seed).shuffle(indices)
    validation_indices = indices[: args.validation_size]
    train_indices = indices[args.validation_size:]
    if args.train_cap > 0:
        train_indices = train_indices[: args.train_cap]

    train_dataset = StreamingRecordDataset(ben_dataset=ds, indices=train_indices)
    eval_dataset = StreamingRecordDataset(ben_dataset=ds, indices=validation_indices)
    return train_dataset, eval_dataset


def _build_training_args(args, output_dir: str, do_eval: bool, current_round: int = 0, epochs=None) -> SFTConfig:
    """Build the per-round SFTConfig.

    ``epochs`` overrides ``args.num_train_epochs``: each round trains 1.0 epoch over
    one slice of the client's pool, so over ``total_rounds`` rounds the client sees
    100% of its data exactly once (matching the centralized single epoch).

    The LR policy is selected by ``args.lr_schedule``:

    - ``global_cosine``: LR scheduling is handled OUTSIDE this function (see
      ``_build_global_optimizer``) via an explicit persistent ``(optimizer, scheduler)``
      pair passed to ``Trainer(optimizers=...)``. Because ``self.optimizer``/``self.lr_scheduler``
      are pre-set from that pair, HF's ``create_optimizer``/``create_scheduler``
      short-circuit on "not None" and never build a second optimizer/scheduler --
      so the scheduler/warmup kwargs below are not consulted, and ``optim`` only
      needs to be a VALID OptimizerNames enum value (``OptimizerNames`` has no
      ``"custom"`` member, so we keep ``adamw_torch``).
    - ``constant``: HF builds a flat ``constant`` scheduler each round, with a
      short 1% warmup ONLY on round 0 (see the round-0 block below).
    - ``sawtooth``: HF builds a fresh ``cosine`` scheduler every round with a 1%
      warmup every round (warmup + decay restarts each round).
    """
    training_args = dict(
        output_dir=output_dir,
        num_train_epochs=epochs if epochs is not None else args.num_train_epochs,
        # Per-round seed: Trainer.__init__ calls set_seed(), so a fixed seed would
        # repeat the same dropout/shuffle order every round. Offset by base_round so
        # a resumed run keeps distinct seeds.
        seed=args.seed + current_round + args.base_round,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=args.logging_steps,
        save_strategy="no",
        learning_rate=args.learning_rate,
        fp16=args.use_fp16,
        bf16=args.use_bf16,
        max_grad_norm=1.0,
        optim="adamw_torch",
        report_to=args.report_to,
        remove_unused_columns=False,
        label_names=["labels"],
        max_length=3072,
        packing=False,
        use_cpu=args.device == "cpu",
        dataloader_num_workers=args.dataloader_num_workers,
    )
    if args.lr_schedule != "global_cosine":
        # HF-driven schedules: pass the scheduler type and warmup to the config so
        # the Trainer builds the per-round (or round-0 only) LR schedule itself.
        _sft_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())
        if args.lr_schedule == "constant":
            training_args["lr_scheduler_type"] = "constant"
            wants_warmup = (current_round == 0)
        else:  # sawtooth: cosine every round, warmup every round
            training_args["lr_scheduler_type"] = "cosine"
            wants_warmup = True
        if wants_warmup:
            if "warmup_ratio" in _sft_params:
                training_args["warmup_ratio"] = 0.01
            else:
                # Older TRL without warmup_ratio: rough 1% warmup (the per-round
                # step count is not known here).
                total_steps = 4000
                training_args["warmup_steps"] = max(1, int(total_steps * 0.01))
    if args.max_steps is not None:
        training_args["max_steps"] = args.max_steps
    if do_eval:
        training_args["eval_strategy"] = "steps"
        training_args["eval_steps"] = args.eval_steps
    else:
        training_args["eval_strategy"] = "no"
    return SFTConfig(**training_args)


def _compute_steps_per_round(args, num_local_examples: int, epochs=None) -> int:
    """Local optimizer steps for ONE round, given this client's fixed dataset size.

    Mirrors EXACTLY how SFTTrainer/HF computes step counts internally
    (``trainer.py`` ``_inner_training_loop``): with ``dataloader_drop_last=False``
    the dataloader length is ``ceil(n / per_device_train_batch_size)`` micro-batches,
    then ``num_update_steps_per_epoch = ceil(len_dataloader / grad_accum)``, and
    for epoch-based training ``max_steps = ceil(num_train_epochs * num_update_steps_per_epoch)``.

    Using the same ceil-formula (rather than a naive ``round(n*e/(b*a))``) keeps
    the global cosine LR schedule in exact sync with the real per-round step count;
    a ``±1``-step-per-round drift otherwise accumulates so the cosine never lands
    on a clean finish. The value returned here is what ``_build_global_optimizer``
    reports as ``steps_per_round`` in its printed schedule line.

    ``epochs`` overrides ``args.num_train_epochs`` (each round trains 1.0 epoch over
    one slice).
    """
    if args.max_steps is not None:
        return max(1, int(args.max_steps))
    local_epochs = epochs if epochs is not None else args.num_train_epochs
    micro_batches_per_epoch = math.ceil(num_local_examples / args.per_device_train_batch_size)
    update_steps_per_epoch = (
        micro_batches_per_epoch // args.gradient_accumulation_steps
        + int(micro_batches_per_epoch % args.gradient_accumulation_steps > 0)
    )
    return max(1, math.ceil(local_epochs * update_steps_per_epoch))


def _build_global_optimizer(args, model, steps_per_round: int):
    """Build a persistent optimizer and ONE global cosine LR schedule over all rounds.

    The client process lives across all rounds but builds a new ``Trainer`` each
    round. Left to itself, every Trainer would reset the Adam moments and restart
    its own warmup + decay (a "sawtooth"), unlike the single smooth decay of the
    centralized baseline. Instead, the optimizer and scheduler are built once,
    before the round loop, and passed to every round's ``Trainer`` via
    ``optimizers=(optimizer, scheduler)``, so:
      - Adam's per-parameter moment estimates persist across round boundaries
        (within this one continuous process run).
      - The LR follows ONE cosine curve over ``total_rounds * steps_per_round``
        total steps -- warmup over the first 1%, then smooth decay to ~0 at the
        very last round's last step, with NO discontinuity at round boundaries.

    Limitation: if the job is resumed from a checkpoint in a new
    process (e.g. after hitting the SLURM wall-clock limit), the optimizer's
    Adam moments cannot be restored (they are not persisted to disk, only the
    LoRA weights are) -- a genuine process restart always resets Adam state.
    The LR *position* in the global schedule, however, correctly resumes from
    ``args.base_round`` (not from 0), via the scheduler's ``last_epoch``.
    """
    total_rounds = max(1, args.total_rounds)
    total_steps = max(1, steps_per_round * total_rounds)
    warmup_steps = max(1, round(total_steps * 0.01))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    # Same optimizer as the centralized trainer (HF "adamw_torch" with its
    # defaults). Note torch.optim.AdamW defaults to weight_decay=0.01 while HF uses
    # 0.0, so weight_decay is set explicitly to keep the two setups identical.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )

    # Resume support: if base_round > 0 (resumed job), start the schedule at
    # the correct GLOBAL step position instead of resetting to step 0.
    resumed_step = args.base_round * steps_per_round
    if resumed_step > 0:
        # Torch's LambdaLR with last_epoch >= 0 raises KeyError unless every
        # param group already carries "initial_lr". We build a FRESH optimizer
        # on every process start (resumed or not), so seed initial_lr first.
        # This keeps the resumed LR position continuous with the uninterrupted
        # schedule (torch reads group["initial_lr"] as the normalization base).
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", args.learning_rate)
    last_epoch = resumed_step - 1 if resumed_step > 0 else -1
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)

    print(
        f"[lr-schedule] global cosine: total_rounds={total_rounds} steps_per_round={steps_per_round} "
        f"total_steps={total_steps} warmup_steps={warmup_steps} resumed_step={resumed_step}",
        flush=True,
    )
    return optimizer, scheduler


def main():
    parser = argparse.ArgumentParser(description="Federated RS-InternVL LoRA client (NVFlare).")
    parser.add_argument("--filter_column", type=str, default=None,
                        help="Annotation attribute that defines this client's partition, e.g. country.")
    parser.add_argument("--filter_values", type=str, default=None,
                        help="Comma-separated values of --filter_column owned by this client.")
    parser.add_argument("--s1_dir", type=str, required=True, help="Sentinel-1 GeoTIFF directory.")
    parser.add_argument("--s2_dir", type=str, required=True, help="Sentinel-2 GeoTIFF directory.")
    parser.add_argument("--img_size", type=int, default=120, help="Image resolution.")
    parser.add_argument("--splits", type=str, default="train,validation",
                        help="Annotation splits to train on. 'bench' (held-out benchmark) is rejected.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the train/validation split.")
    parser.add_argument("--validation_size", type=int, default=25, help="Validation samples per client.")
    parser.add_argument("--train_cap", type=int, default=0,
                        help="Max train samples per client (0 = all remaining).")
    parser.add_argument("--hf_path", type=str, default=None,
                        help="Annotation source (HF dataset id or local directory).")
    parser.add_argument("--s2_bands", type=str, default="rs", choices=("rs", "all"),
                        help="S2 bands read from disk ('rs' = 10 bands, no B01/B09). Must match the "
                             "centralized baseline.")
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_MODEL_NAME_OR_PATH, help="HuggingFace model ID or local path.")
    parser.add_argument("--lr_schedule", type=str, default="global_cosine",
                        choices=("sawtooth", "constant", "global_cosine"),
                        help="LR policy. 'global_cosine' (default): persistent per-client optimizer + ONE "
                             "cosine over the whole training (warmup in round 0 only). 'constant': flat LR per "
                             "round, warmup in round 0 only. 'sawtooth': fresh cosine with warmup every round. "
                             "See _build_training_args().")
    parser.add_argument("--total_rounds", type=int, default=20,
                        help="Total federated rounds the GLOBAL cosine LR schedule spans. Must equal the "
                             "server's total num_rounds (NOT the remaining rounds after a resume). Combined "
                             "with --base_round, this positions the schedule correctly across resumptions.")
    parser.add_argument("--aggregator", type=str, default="naive", choices=("naive", "hlora"),
                        help="Server-side aggregator in use (forwarded by job.py). Only used to decide whether "
                             "the persistent optimizer's Adam state must be cleared each round (see "
                             "--reset_optimizer_state).")
    parser.add_argument("--reset_optimizer_state", type=str, default="auto", choices=("auto", "always", "never"),
                        help="global_cosine only: clear the persistent optimizer's Adam moments after the global "
                             "adapter is loaded each round. 'auto' = clear only for --aggregator hlora, whose SVD "
                             "re-factorization rotates the LoRA factor basis every round so per-coordinate Adam "
                             "moments no longer refer to the same directions. The LR schedule position is kept.")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional max steps per round.")
    parser.add_argument("--num_train_epochs", type=float, default=1.0,
                        help="Ignored: each round trains 1.0 epoch over one of --total_rounds disjoint slices.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Peak learning rate (centralized control uses 1e-4). "
                             "LR policy selected by --lr_schedule; see _build_training_args().")
    parser.add_argument("--per_device_train_batch_size", type=int, default=2, help="Training batch size.")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2, help="Evaluation batch size.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--logging_steps", type=int, default=10, help="Logging interval.")
    parser.add_argument("--eval_steps", type=int, default=25, help="Evaluation interval.")
    parser.add_argument("--eval_subset_size", type=int, default=0, help="Max validation samples per round (0 = full).")
    parser.add_argument("--score_mode", type=str, default="threshold", choices=SCORE_MODES,
                        help="Per-round validation scoring, see eval_utils.evaluate_task_accuracy.")
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="Max tokens generated per eval sample (128 fits typical BigEarthNet captions).")
    parser.add_argument("--report_to", type=str, default="none", help="Trainer reporting backend.")
    parser.add_argument("--work_dir", type=str, default=None, help="Working directory for round outputs.")
    parser.add_argument("--lora_rank", type=int, default=8, help="Local LoRA rank.")
    parser.add_argument("--metrics_csv", type=str, default=None, help="Optional path to a per-round metrics CSV.")
    parser.add_argument("--base_round", type=int, default=0,
                        help="Absolute round offset added to job-local round numbers (used when resuming).")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run on: cpu or cuda.")
    parser.add_argument("--use_bf16", action="store_true", help="Enable bfloat16 training (GPU).")
    parser.add_argument("--use_fp16", action="store_true", help="Enable float16 training (GPU).")
    parser.add_argument("--gradient_checkpointing", action="store_true", help="Enable gradient checkpointing (GPU).")
    parser.add_argument("--dataloader_num_workers", type=int, default=0,
                        help="Dataloader worker processes (0 = main process; raise on HPC for I/O throughput).")
    parser.add_argument("--stall_timeout", type=float, default=900.0,
                        help="Watchdog: kill the client if a load/train/eval phase makes no progress this many seconds.")
    parser.add_argument("--wait_timeout", type=float, default=2700.0,
                        help="Watchdog: kill the client if it waits this long for the next global model (server-side stall).")
    parser.add_argument("--task", type=str, default=None,
                        choices=("binary", "mcq", "captioning", "bounding box"),
                        help="Filter to a single task type for per-task fine-tuning (paper Section 4.2). "
                             "None = all tasks (multi-task).")
    parser.add_argument("--save_local_adapter_dir", type=str, default=None,
                        help="Optional dir to save this client's local (pre-aggregation) adapter after "
                             "each round, e.g. site-1_local_round-000.pt. Disabled by default.")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(0))

    if args.device not in ("cpu", "cuda"):
        raise ValueError(f"--device must be 'cpu' or 'cuda', got {args.device!r}.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False.")
    if args.use_bf16 and args.use_fp16:
        raise ValueError("--use_bf16 and --use_fp16 are mutually exclusive.")
    device = torch.device(args.device)

    torch_dtype = torch.float32
    if args.use_bf16:
        torch_dtype = torch.bfloat16
    elif args.use_fp16:
        torch_dtype = torch.float16

    # Seed before any model/optimizer construction (each round's Trainer re-seeds
    # with seed + round, see _build_training_args).
    set_seed(args.seed)

    flare.init()
    client_name = flare.system_info().get("site_name", "unknown")
    _start_watchdog(args.stall_timeout, args.wait_timeout)

    train_dataset, eval_dataset = _load_client_split(args)
    print(f"site={client_name}, s2_bands={args.s2_bands}, inputs: RGB image + S1 tensor + S2 tensor")
    processor = AutoProcessor.from_pretrained(args.model_name_or_path, trust_remote_code=True)

    if len(train_dataset) == 0:
        raise ValueError("No training samples found.")
    eval_len = len(eval_dataset) if eval_dataset is not None else 0
    print(f"site={client_name}, train_samples={len(train_dataset)}, validation_samples={eval_len}, local_lora_rank={args.lora_rank}")

    model = create_rs_internvl_model(
        model_name_or_path=args.model_name_or_path,
        lora_rank=args.lora_rank,
        device=device,
        torch_dtype=torch_dtype,
    )
    print(f"site={client_name}, device={device}, base_dtype={torch_dtype}")
    model.print_trainable_parameters()

    if args.work_dir is None:
        work_dir = os.path.join(os.getcwd(), "checkpoints")
    else:
        work_dir = os.path.abspath(args.work_dir)
    os.makedirs(work_dir, exist_ok=True)

    # Disjoint slices: the client's pool is split into `total_rounds` slices and
    # each round trains 1.0 epoch on exactly one of them, so every sample is seen
    # once over the whole run (= one pooled epoch, like the centralized baseline).
    # Training on a fraction of the full pool per round does NOT work: every round
    # builds a new Trainer, which calls set_seed(), so the sampler would draw the
    # same first few percent of the pool every round.
    total_rounds = max(1, args.total_rounds)
    pool_indices = list(train_dataset.indices)
    pool_n = len(pool_indices)
    max_slice_len = max(1, math.ceil(pool_n / total_rounds))  # sizes the global cosine schedule
    per_round_epochs = 1.0
    if args.num_train_epochs != 1.0:
        print(
            f"[slice-mode] --num_train_epochs={args.num_train_epochs} is ignored: each round trains "
            f"1.0 epoch over one of {total_rounds} slices (1 pooled epoch in total). "
            f"Change --total_rounds to change the number of slices.",
            flush=True,
        )
    print(
        f"[slice-mode] total_rounds={total_rounds}, pool_n={pool_n}, "
        f"max_slice_len={max_slice_len} (1 pooled epoch, disjoint, 100% coverage)",
        flush=True,
    )

    # global_cosine: one persistent optimizer + scheduler for all rounds (see
    # _build_global_optimizer). constant/sawtooth: HF builds them every round.
    persistent_optimizer = None
    if args.lr_schedule == "global_cosine":
        steps_per_round = _compute_steps_per_round(args, max_slice_len, epochs=per_round_epochs)
        persistent_optimizer = _build_global_optimizer(args, model, steps_per_round)

    # HLoRA re-factorizes the aggregated update via SVD every round, so the LoRA
    # A/B coordinates the client receives are a rotated basis relative to the ones
    # its Adam moments were accumulated on. Clearing the state (moments + step
    # counts) avoids applying stale per-coordinate statistics; the LR scheduler is
    # untouched, so the global cosine position is preserved.
    reset_opt_state = persistent_optimizer is not None and (
        args.reset_optimizer_state == "always"
        or (args.reset_optimizer_state == "auto" and args.aggregator == "hlora")
    )
    print(
        f"site={client_name}, [optim] aggregator={args.aggregator} lr_schedule={args.lr_schedule} "
        f"reset_optimizer_state={args.reset_optimizer_state} -> clear Adam state each round: {reset_opt_state}",
        flush=True,
    )

    _set_phase("waiting")
    while flare.is_running():
        input_model = flare.receive()
        if input_model is None:
            break
        _set_phase("working")

        current_round = input_model.current_round
        received_mb = params_size_mb(input_model.params)
        print(f"site={client_name}, round={current_round}, received adapter size: {received_mb:.2f} MB")
        site_rank_map = build_uniform_lora_rank_map(input_model.params.keys(), args.lora_rank)
        local_adapter_state = truncate_global_bank_for_site(input_model.params, site_rank_map)
        apply_adapter_state(model, local_adapter_state)
        if reset_opt_state:
            _opt = persistent_optimizer[0]
            _n_cleared = len(_opt.state)
            _opt.state.clear()
            print(
                f"site={client_name}, round={current_round}, [optim] cleared Adam state for {_n_cleared} "
                f"param tensors (aggregator={args.aggregator}); LR schedule position kept "
                f"(lr={_opt.param_groups[0]['lr']:.3e})",
                flush=True,
            )
        model.train()

        if eval_dataset is not None:
            if args.eval_subset_size > 0 and len(eval_dataset) > args.eval_subset_size:
                subset_indices = random.Random(42 + current_round).sample(
                    range(len(eval_dataset)), args.eval_subset_size
                )
                round_eval_dataset = StreamingRecordDataset(
                    ben_dataset=eval_dataset.ben_dataset,
                    indices=[eval_dataset.indices[i] for i in subset_indices],
                )
            else:
                round_eval_dataset = eval_dataset
        else:
            round_eval_dataset = None

        round_output_dir = os.path.join(work_dir, f"round-{current_round}")
        if os.path.isdir(round_output_dir):
            shutil.rmtree(round_output_dir)

        round_start_time = time.perf_counter()
        # This round's slice. abs_round % total_rounds maps the (resume-aware) global
        # round to its slice, so a resumed run continues at the right slice.
        abs_round = current_round + args.base_round
        k = abs_round % total_rounds
        # Floor-division tiling: slice sizes are floor(N/R) or +1. Tiny smoke-test
        # pools (N <= R) could give empty slices, so clamp to at least one sample.
        lo = (k * pool_n) // total_rounds
        hi = ((k + 1) * pool_n) // total_rounds
        if hi <= lo:
            hi = min(lo + 1, pool_n)
            lo = hi - 1 if hi > 0 else 0
        print(
            f"[slice-mode] site={client_name}, round={current_round}, k={k} "
            f"slice=[{lo}:{hi}) of N={pool_n} (len={hi - lo})",
            flush=True,
        )
        round_pool = StreamingRecordDataset(ben_dataset=train_dataset.ben_dataset, indices=pool_indices[lo:hi])
        hf_train = wrap_as_hf_dataset(round_pool)
        hf_eval = wrap_as_hf_dataset(round_eval_dataset) if round_eval_dataset is not None else None
        trainer_kwargs = dict(
            model=model,
            args=_build_training_args(args, round_output_dir, hf_eval is not None,
                                      current_round=current_round, epochs=per_round_epochs),
            train_dataset=hf_train,
            eval_dataset=hf_eval,
            processing_class=processor,
            callbacks=[_ProgressCallback()],
        )
        if persistent_optimizer is not None:
            optimizer, scheduler = persistent_optimizer
            trainer_kwargs["optimizers"] = (optimizer, scheduler)
        trainer = NaNResilientSFTTrainer(**trainer_kwargs)
        trainer.data_collator = SensorDataCollator(trainer.data_collator)

        train_result = trainer.train()
        _touch_progress()
        train_runtime_sec = time.perf_counter() - round_start_time
        train_loss = float(getattr(train_result, "training_loss", float("nan")))
        metrics = {"loss": train_loss}

        if round_eval_dataset is not None:
            eval_start_time = time.perf_counter()
            eval_metrics = trainer.evaluate()
            _touch_progress()
            eval_runtime_sec = time.perf_counter() - eval_start_time
            eval_loss = float(eval_metrics["eval_loss"])
            metrics["eval_loss"] = eval_loss
            metrics["neg_eval_loss"] = -eval_loss
        else:
            eval_runtime_sec = 0.0

        task_eval = None
        task_eval_runtime = 0.0
        if round_eval_dataset is not None:
            task_start_time = time.perf_counter()
            task_eval = evaluate_task_accuracy(
                model=model, processor=processor, records=round_eval_dataset,
                score_mode=args.score_mode, max_new_tokens=args.max_new_tokens,
            )
            _touch_progress()
            task_eval_runtime = time.perf_counter() - task_start_time
            metrics["acc_overall"] = task_eval["overall"]
            for type_name in ("binary", "mcq", "captioning", "bounding box"):
                key = f"acc_{type_name.replace(' ', '_')}"
                metrics[key] = task_eval[key]

        params = {"model." + key: value for key, value in get_adapter_state_dict(model).items()}
        if args.save_local_adapter_dir:
            os.makedirs(args.save_local_adapter_dir, exist_ok=True)
            abs_round = current_round + args.base_round
            local_path = os.path.join(
                args.save_local_adapter_dir, f"{client_name}_local_round-{abs_round:03d}.pt"
            )
            torch.save({"model": get_adapter_state_dict(model)}, local_path)
            print(f"site={client_name}, round={current_round}, saved local adapter -> {local_path}",
                  flush=True)
        sent_mb = params_size_mb(params)
        round_runtime_sec = time.perf_counter() - round_start_time

        if args.metrics_csv:
            absolute_round = current_round + args.base_round
            append_metrics_csv(
                args.metrics_csv,
                {
                    "round": absolute_round,
                    "train_loss": train_loss,
                    "eval_loss": metrics.get("eval_loss"),
                    "acc_overall": metrics.get("acc_overall"),
                    "acc_binary": metrics.get("acc_binary"),
                    "acc_mcq": metrics.get("acc_mcq"),
                    "acc_captioning": metrics.get("acc_captioning"),
                    "acc_bounding_box": metrics.get("acc_bounding_box"),
                    "n_binary": task_eval["per_type"]["binary"]["total"] if task_eval else 0,
                    "n_mcq": task_eval["per_type"]["mcq"]["total"] if task_eval else 0,
                    "n_captioning": task_eval["per_type"]["captioning"]["total"] if task_eval else 0,
                    "n_bounding_box": task_eval["per_type"]["bounding box"]["total"] if task_eval else 0,
                    "eval_runtime_sec": task_eval_runtime,
                    "num_examples": len(round_pool),
                    "lora_rank": args.lora_rank,
                },
                client_name,
            )

        meta = {"num_examples": len(round_pool)}
        if args.max_steps is not None:
            meta[FLMetaKey.NUM_STEPS_CURRENT_ROUND] = args.max_steps
        flare.send(flare.FLModel(params_type=flare.ParamsType.FULL, params=params, metrics=metrics, meta=meta))
        _set_phase("waiting")
        print(
            f"site={client_name}, round={current_round}, local_lora_rank={args.lora_rank}, "
            f"train_runtime_sec={train_runtime_sec:.2f}, eval_runtime_sec={eval_runtime_sec:.2f}, "
            f"round_runtime_sec={round_runtime_sec:.2f}"
        )
        print(f"site={client_name}, round={current_round}, sent updated adapter size: {sent_mb:.2f} MB")
        if task_eval is not None:
            print(
                f"site={client_name}, round={current_round}, held-out task accuracy: "
                f"{summarize_eval(task_eval)} (eval_runtime_sec={task_eval_runtime:.2f})"
            )
        sys.stdout.flush()

        del trainer, params, input_model
        free_memory()


if __name__ == "__main__":
    main()
