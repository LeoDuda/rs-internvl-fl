"""
Centralized (non-federated) RS-InternVL LoRA fine-tuning on BigEarthNet.txt.

The single-node, all-data counterpart of the federated run, so the two can be
compared on equal footing:

- Same model, LoRA configuration, optimizer and data pipeline as ``client.py``.
- Trains one model on all selected data (optionally restricted to some countries
  with ``--countries``, e.g. a single-site "local-only" baseline).
- Saves the adapter in the same ``{"model": <state_dict>}`` format as the
  federated checkpoints, so ``run_heldout_eval.py`` scores both identically.
- Resumes automatically from the newest complete ``checkpoint-N`` in
  ``--output_dir`` (e.g. after a SLURM time limit).

Usage (multi-GPU via accelerate, see scripts/train_centralized.sbatch):
    accelerate launch --num_processes 4 src/train_centralized.py \
        --s1_dir $DATA_ROOT/BigEarthNet-S1 --s2_dir $DATA_ROOT/BigEarthNet-S2 \
        --hf_path $DATA_ROOT/bigearthnet-txt \
        --device cuda --use_bf16 --gradient_checkpointing \
        --per_device_train_batch_size 4 --output_dir runs/centralized_all
"""

from __future__ import annotations

import argparse
import csv
import inspect
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ben_data_utils import (StreamingRecordDataset, build_balanced_indices,  # noqa: E402
                            selftest_sensor_inputs, wrap_as_hf_dataset)
from data_loader import create_ben_dataset  # noqa: E402
from model import DEFAULT_MODEL_NAME_OR_PATH, create_rs_internvl_model, get_adapter_state_dict  # noqa: E402
from rs_internvl import SensorDataCollator  # noqa: E402
from trainer_utils import NaNResilientSFTTrainer  # noqa: E402
from transformers import AutoProcessor, TrainerCallback  # noqa: E402
from trl import SFTConfig  # noqa: E402


class _ProgressCallback(TrainerCallback):
    """Print a heartbeat on each log step so progress is visible in the .out file."""

    start_time = time.time()

    def on_log(self, args, state, control, **kwargs):
        elapsed = time.time() - self.start_time
        loss = kwargs.get('logs', {}).get('loss', float('nan'))
        print(f"  step={state.global_step} loss={loss:.4f} "
              f"elapsed={elapsed:.0f}s", flush=True)
        if "eval_loss" in kwargs.get("logs", {}):
            print(f"  eval_loss={kwargs['logs']['eval_loss']:.4f}", flush=True)


class _MemoryMonitor(TrainerCallback):
    """Log peak GPU and CPU memory every ``logging_steps``.

    GPU: ``torch.cuda.max_memory_allocated`` (peak reset after each log).
    CPU: psutil RSS if available, otherwise ``resource.getrusage``.
    Warns when GPU memory exceeds ``gpu_warn_threshold_gb``.
    """

    def __init__(self, gpu_warn_threshold_gb: float = 68.0):
        self.gpu_warn_threshold_gb = gpu_warn_threshold_gb
        self._has_cuda = torch.cuda.is_available()
        self._has_psutil = False
        try:
            import psutil
            self._psutil = psutil
            self._has_psutil = True
        except ImportError:
            self._psutil = None
        self.peak_gpu_gb = 0.0
        self.peak_cpu_gb = 0.0

    def on_log(self, args, state, control, **kwargs):
        logs = kwargs.get("logs", {})
        loss = logs.get("loss", float("nan"))
        step = state.global_step

        gpu_mem_gb = 0.0
        if self._has_cuda:
            gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            torch.cuda.reset_peak_memory_stats()

        cpu_mem_gb = 0.0
        if self._has_psutil:
            cpu_mem_gb = self._psutil.Process().memory_info().rss / (1024 ** 3)
        else:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
            cpu_mem_gb = rss / (1024 ** 3) if sys.platform == "darwin" else rss / (1024 ** 2)

        self.peak_gpu_gb = max(self.peak_gpu_gb, gpu_mem_gb)
        self.peak_cpu_gb = max(self.peak_cpu_gb, cpu_mem_gb)

        logs["gpu_mem_gb"] = round(gpu_mem_gb, 2)
        logs["cpu_mem_gb"] = round(cpu_mem_gb, 2)

        warn = ""
        if gpu_mem_gb > self.gpu_warn_threshold_gb:
            warn = f" [WARN: GPU mem > {self.gpu_warn_threshold_gb:.0f}GB]"

        print(f"  step={step} loss={loss:.4f} gpu_mem_gb={gpu_mem_gb:.2f} "
              f"cpu_mem_gb={cpu_mem_gb:.2f}{warn}", flush=True)

    def on_train_end(self, args, state, control, **kwargs):
        print(f"  [memory] peak GPU: {self.peak_gpu_gb:.2f} GB, peak CPU: {self.peak_cpu_gb:.2f} GB", flush=True)


COMPLETE_MARKER = "TRAINING_COMPLETE"
_ADAPTER_FILES = ("adapter_model.safetensors", "adapter_model.bin")
_WEIGHT_FILES = _ADAPTER_FILES + ("model.safetensors", "pytorch_model.bin")


def _find_resumable_checkpoint(output_dir: str) -> str | None:
    """Newest COMPLETE HF checkpoint-<step> dir in output_dir, or None.

    A checkpoint counts as complete only if its weights, optimizer, scheduler and
    trainer_state.json are all present, so a save interrupted by the SLURM wall
    clock is skipped in favour of the previous (complete) one.
    """
    if not os.path.isdir(output_dir):
        return None
    candidates = []
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if name.startswith("checkpoint-") and os.path.isdir(path):
            try:
                candidates.append((int(name.split("-")[-1]), path))
            except ValueError:
                continue
    for _step, path in sorted(candidates, reverse=True):
        files = set(os.listdir(path))
        has_weights = any(f in files for f in _WEIGHT_FILES)
        has_opt = any(f.startswith("optimizer.") for f in files)
        has_sched = "scheduler.pt" in files
        if has_weights and has_opt and has_sched and "trainer_state.json" in files:
            return path
        print(f"[resume] skipping incomplete checkpoint {path}", flush=True)
    return None


def build_training_args(args, output_dir: str, do_eval: bool) -> SFTConfig:
    """SFTConfig for the paper recipe: AdamW, cosine schedule, 1% warmup, grad-clip 1.0."""
    training_args = dict(
        output_dir=output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        optim="adamw_torch",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=5000,
        save_total_limit=2,
        learning_rate=args.learning_rate,
        fp16=args.use_fp16,
        bf16=args.use_bf16,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"],
        packing=False,
        use_cpu=args.device == "cpu",
        dataloader_num_workers=args.dataloader_num_workers,
    )

    _sft_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())

    if args.warmup_steps is not None:
        training_args["warmup_steps"] = args.warmup_steps
        if "warmup_ratio" in _sft_params:
            training_args["warmup_ratio"] = 0.0
    elif "warmup_ratio" in _sft_params:
        training_args["warmup_ratio"] = 0.01
    else:
        # Older TRL without warmup_ratio: 1% of the planned steps.
        if args.max_steps is not None:
            total_steps = args.max_steps
        else:
            total_steps = getattr(args, "_steps_per_epoch", None) or 4000
        training_args["warmup_steps"] = max(1, int(total_steps * 0.01))

    if "max_length" in _sft_params:
        training_args["max_length"] = 3072
    elif "max_seq_length" in _sft_params:
        training_args["max_seq_length"] = 3072

    if args.max_steps is not None:
        training_args["max_steps"] = args.max_steps
    if do_eval:
        training_args["eval_strategy"] = "steps"
        training_args["eval_steps"] = args.eval_steps
    else:
        training_args["eval_strategy"] = "no"
    return SFTConfig(**training_args)


def parse_args():
    """Parse command-line arguments for centralized training."""
    parser = argparse.ArgumentParser(description="Centralized RS-InternVL LoRA training on BigEarthNet.txt.")
    parser.add_argument("--s1_dir", type=str, required=True)
    parser.add_argument("--s2_dir", type=str, required=True)
    parser.add_argument("--hf_path", type=str, default=None,
                        help="Local mirror of BigEarthNet.txt annotations (offline HPC).")
    parser.add_argument("--splits", type=str, default="train,validation",
                        help="Comma-separated annotation splits to train on. 'bench' is rejected.")
    parser.add_argument("--countries", type=str, default=None,
                        help="Comma-separated country names to RESTRICT training to (None = all countries). "
                             "Use e.g. 'Finland' for a single-country 'local-only' baseline to compare against "
                             "federated learning. Applied via create_ben_dataset(countries=[...]).")
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_MODEL_NAME_OR_PATH)
    parser.add_argument("--img_size", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora_rank", type=int, default=8, help="LoRA rank (paper: 8, alpha 32).")
    parser.add_argument("--validation_size", type=int, default=200,
                        help="Samples held out for eval_loss tracking during training.")
    parser.add_argument("--sample_cap", type=int, default=0,
                        help="Max training samples (0 = all). Use for smoke tests.")
    parser.add_argument("--output_dir", type=str, default="./centralized",
                        help="Where adapter + training log are written.")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Total optimizer steps (None = run --num_train_epochs).")
    parser.add_argument("--num_train_epochs", type=int, default=1,
                        help="Number of training epochs (used when max_steps is None).")
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--dataloader_num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--use_fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--s2_bands", type=str, default="rs", choices=("rs", "all"),
                        help="S2 bands read from disk: 'rs' (10 bands, no B01/B09; default) or 'all' (12 bands). "
                             "The model uses the same 10 bands either way; 'rs' just skips two reads.")
    parser.add_argument("--task", type=str, default=None,
                        choices=("binary", "mcq", "captioning", "bounding box"),
                        help="Filter to a single task type for per-task fine-tuning (paper Section 4.2). "
                             "None = all tasks (multi-task).")
    parser.add_argument("--warmup_steps", type=int, default=None,
                        help="LR warmup in optimizer steps (None = warmup_ratio 1 percent). "
                             "A short warmup (5-30) avoids the fragile near-init regime that makes "
                             "long-sequence (captioning) runs explode.")
    parser.add_argument("--sensor_scale", type=float, default=1.0,
                        help="Scale factor on the S1/S2 sensor tokens. <1 damps the effect of the "
                             "randomly initialized projections early in training; 1.0 = off.")
    parser.add_argument("--balance_key", type=str, default=None,
                        help="Comma-separated attribute name(s) to rebalance the TRAINING pool "
                             "against (e.g. 'country', 'country,season', "
                             "'country,season,climate_zone'). None (default) = natural "
                             "distribution, unchanged. Attacks label-prior mode collapse on "
                             "the captioning task (e.g. Finland+Spring over-representation) by "
                             "resampling train_indices with replacement so each joint value of "
                             "the key is seen roughly equally often. Validation/bench indices "
                             "are NEVER rebalanced, so eval metrics stay paper-comparable.")
    parser.add_argument("--balance_power", type=float, default=0.5,
                        help="Interpolates natural (0.0) -> full inverse-frequency (1.0) "
                             "balancing of --balance_key. 0.5 (sqrt-inverse) is the default "
                             "compromise: substantially upweights rare combinations without "
                             "extreme repeat rates on near-singleton cells (e.g. Kosovo, "
                             "Switzerland, Luxembourg in BigEarthNet.txt). Only used when "
                             "--balance_key is set.")
    parser.add_argument("--balance_seed", type=int, default=None,
                        help="Seed for the balancing resample draw (None = reuse --seed). "
                             "Independent of the train/val split seed.")
    parser.add_argument("--no_resume", action="store_true",
                        help="Always start from scratch. By default training resumes automatically from the "
                             "newest complete checkpoint-<step> in --output_dir (e.g. after the SLURM wall "
                             "clock), and exits immediately if a previous run in --output_dir already finished.")
    return parser.parse_args()


def main():
    """Main training entry point."""
    args = parse_args()

    if args.use_bf16 and args.use_fp16:
        raise ValueError("--use_bf16 and --use_fp16 are mutually exclusive.")
    torch_dtype = torch.bfloat16 if args.use_bf16 else (torch.float16 if args.use_fp16 else torch.float32)
    device = torch.device(args.device)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()] or ["train", "validation"]
    if "bench" in splits:
        raise ValueError(
            "The 'bench' split is the held-out benchmark (1,082 manually verified image pairs, "
            "15,029 annotations) "
            "and must never be used for training. Remove 'bench' from --splits."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    if not args.no_resume and os.path.isfile(os.path.join(args.output_dir, COMPLETE_MARKER)):
        print(f"[resume] {args.output_dir} already contains a finished run ({COMPLETE_MARKER}); nothing to do. "
              f"Use a new --output_dir or --no_resume to train again.", flush=True)
        return

    task_types = [args.task] if args.task else None
    print(f"Scanning BigEarthNet annotations (splits={splits}, task={args.task or 'all'}, countries={args.countries or 'all'}) ...")
    country_list = [c.strip() for c in args.countries.split(",") if c.strip()] if args.countries else None
    ds = create_ben_dataset(
        s1_dir=args.s1_dir,
        s2_dir=args.s2_dir,
        splits=splits,
        types=task_types,
        countries=country_list,
        debug_size=0,
        img_size=args.img_size,
        auto_download=False,
        seed=args.seed,
        hf_path=args.hf_path,
        s2_bands=args.s2_bands,
    )
    print(f"Full dataset size: {len(ds)}")

    selftest_sensor_inputs(ds, seed=args.seed)

    # Deterministic train/validation split (same style as the federated client).
    indices = list(range(len(ds)))
    random.Random(args.seed).shuffle(indices)
    validation_indices = indices[: args.validation_size]
    train_indices = indices[args.validation_size:]
    if args.sample_cap > 0:
        train_indices = train_indices[: args.sample_cap]

    if args.balance_key:
        balance_keys = [k.strip() for k in args.balance_key.split(",") if k.strip()]
        balance_seed = args.balance_seed if args.balance_seed is not None else args.seed
        print(f"[info] Rebalancing TRAINING indices by {balance_keys} "
              f"(power={args.balance_power}, seed={balance_seed}); "
              f"validation indices are left at the natural distribution.")
        train_indices = build_balanced_indices(
            ben_dataset=ds,
            indices=train_indices,
            balance_keys=balance_keys,
            power=args.balance_power,
            seed=balance_seed,
        )

    train_dataset = StreamingRecordDataset(ben_dataset=ds, indices=train_indices)
    eval_dataset = StreamingRecordDataset(ben_dataset=ds, indices=validation_indices)
    print(f"Streaming dataset: {len(train_dataset)} train + {len(eval_dataset)} val (lazy loading)")

    effective_batch = args.per_device_train_batch_size * args.gradient_accumulation_steps
    if args.device == "cuda":
        effective_batch *= torch.cuda.device_count()
    steps_per_epoch = len(train_dataset) // effective_batch if effective_batch > 0 else float('inf')
    print(f"[info] Effective batch size: {effective_batch}")
    print(f"[info] Steps per epoch: {steps_per_epoch}")
    print(f"[info] Warmup steps: {max(1, int(steps_per_epoch * 0.01))} (1% of epoch)")
    if args.max_steps:
        epochs_planned = args.max_steps / max(steps_per_epoch, 1)
        print(f"[info] Max steps: {args.max_steps} (~{epochs_planned:.2f} epochs)")

    args._steps_per_epoch = steps_per_epoch  # used for the warmup fallback in build_training_args

    train_dataset = wrap_as_hf_dataset(train_dataset)
    eval_dataset = wrap_as_hf_dataset(eval_dataset)

    processor = AutoProcessor.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    model = create_rs_internvl_model(model_name_or_path=args.model_name_or_path, lora_rank=args.lora_rank,
                                     device=device, torch_dtype=torch_dtype)
    print(f"device={device}, base_dtype={torch_dtype}")
    model.print_trainable_parameters()

    if args.sensor_scale != 1.0:
        try:
            model.get_base_model().sensor_scale = args.sensor_scale
        except Exception:
            model.sensor_scale = args.sensor_scale
        print(f"[info] sensor_scale={args.sensor_scale} (S1/S2 tokens)")

    callbacks = [_ProgressCallback()]
    if args.device == "cuda":
        callbacks.append(_MemoryMonitor())

    trainer = NaNResilientSFTTrainer(
        model=model,
        args=build_training_args(args, args.output_dir, do_eval=len(eval_dataset) > 0),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if len(eval_dataset) > 0 else None,
        processing_class=processor,
        callbacks=callbacks,
    )
    trainer.data_collator = SensorDataCollator(trainer.data_collator)
    _ProgressCallback.start_time = time.time()

    # Sanity check of the labels. With the pinned TRL version the collator masks only
    # padding with -100 (the loss covers the whole sequence, see README), so this only
    # confirms that padding is excluded from the loss. Batches of equal-length sequences
    # contain no padding, so a missing -100 is a warning, not an error.
    if len(eval_dataset) > 0:
        n_check_batches = 8
        masked_batches = 0
        checked = 0
        for sample_batch in iter(trainer.get_eval_dataloader()):
            labels = sample_batch["labels"]
            if (labels == -100).any().item():
                masked_batches += 1
            checked += 1
            if checked >= n_check_batches:
                break
        if checked and masked_batches == 0:
            print(f"[warn] none of {checked} sampled batches contains masked (-100) label "
                  "positions; check the TRL version and data collator if sequences are padded.")
        elif checked:
            print(f"[info] label masking: {masked_batches}/{checked} sampled batches contain "
                  "-100 (padding excluded from the loss)")

    resume_ckpt = None if args.no_resume else _find_resumable_checkpoint(args.output_dir)
    if resume_ckpt:
        print(f"[resume] continuing from {resume_ckpt}", flush=True)
    else:
        print(f"[resume] no checkpoint in {args.output_dir} -> fresh start", flush=True)
    print("Training ...")
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    train_loss = float(getattr(train_result, "training_loss", float("nan")))
    print(f"Final training loss: {train_loss:.4f}")

    # Save the adapter twice: a timestamped file (never overwritten) and a stable
    # centralized_model_<task>.pt pointing at the latest run (what the eval script
    # picks up by default). Only the main process writes under DDP.
    is_main_process = getattr(trainer.args, "process_index", 0) == 0
    if is_main_process:
        task_tag = (args.task or "all").replace(" ", "_")
        run_tag = "centralized"
        timestamp = time.strftime("%Y%m%dT%H%M%S")
        adapter_state = {"model": get_adapter_state_dict(model)}

        timestamped_fname = f"centralized_model_{task_tag}_{run_tag}_{timestamp}.pt"
        timestamped_path = os.path.join(args.output_dir, timestamped_fname)
        torch.save(adapter_state, timestamped_path)
        print(f"Adapter saved to {timestamped_path}")

        stable_fname = f"centralized_model_{task_tag}.pt"
        stable_path = os.path.join(args.output_dir, stable_fname)
        torch.save(adapter_state, stable_path)
        print(f"Adapter also saved to {stable_path} (stable name -> latest run, "
              f"for existing eval-script auto-discovery)")

        log_path = os.path.join(args.output_dir, "training_summary.csv")
        peak_gpu = 0.0
        peak_cpu = 0.0
        for cb in callbacks:
            if isinstance(cb, _MemoryMonitor):
                peak_gpu = cb.peak_gpu_gb
                peak_cpu = cb.peak_cpu_gb
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "run_tag", "checkpoint", "train_loss", "num_train_samples",
                             "num_val_samples", "lora_rank", "max_steps", "peak_gpu_mem_gb",
                             "peak_cpu_mem_gb"])
            writer.writerow([timestamp, run_tag, timestamped_fname, train_loss, len(train_dataset),
                             len(eval_dataset), args.lora_rank, args.max_steps, round(peak_gpu, 2),
                             round(peak_cpu, 2)])
        print(f"Summary written to {log_path}")
        with open(os.path.join(args.output_dir, COMPLETE_MARKER), "w") as f:
            f.write(f"{timestamp} {timestamped_fname}\n")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
