"""
NVFlare job for federated RS-InternVL LoRA fine-tuning (FedAvg, simulator).

Partitions BigEarthNet.txt into non-IID clients (whole countries, seasons or
climate zones per client), then runs ``client.py`` on every site in the NVFlare
simulator. Run from the repository root (see scripts/train_federated.sbatch):

    python src/job.py --n_clients 4 --num_rounds 20 --partition country \
        --s1_dir ... --s2_dir ... --device cuda --use_bf16 --gpu_config 0,1,2,3

Features:
- per-round checkpoints (``FL_global_model_round-<NNN>.pt`` + ``round_state.json``)
- resume from the latest checkpoint with ``--resume``
- per-client, per-round metrics CSV (train loss, eval loss, per-task accuracy)
- server aggregation: naive factor averaging or HLoRA (``--aggregator``)
- optional MLflow tracking + model registry (``--mlflow``, see mlflow_tracking.py)
"""

from __future__ import annotations

import argparse
import os
import random
import shlex
import threading
import time

from checkpointing import (
    VersionedPTFileModelPersistor,
    latest_checkpoint_path,
    load_round_state,
)
from custom_aggregators import HLoRAMaxRankAggregator, NaiveMaxRankAggregator
from mlflow_tracking import finish_job_run, start_job_run
from model import DEFAULT_MODEL_NAME_OR_PATH

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv


def define_parser():
    parser = argparse.ArgumentParser(description="Federated RS-InternVL LoRA fine-tuning with FedAvg (NVFlare).")
    parser.add_argument("--job_name", type=str, default="rs-internvl-fl", help="Job/workspace name.")
    parser.add_argument("--n_clients", type=int, default=4, help="Number of federated clients.")
    parser.add_argument("--num_rounds", type=int, default=20, help="Total federated rounds.")
    parser.add_argument("--partition", type=str, default="country",
                        choices=("country", "season", "climate_zone"),
                        help="Non-IID partition: whole groups of this attribute are assigned to one client.")
    parser.add_argument("--samples", type=int, default=0,
                        help="Total sample budget distributed across clients, proportional to group sizes "
                             "(0 = all annotation rows).")
    parser.add_argument("--validation_size_per_client", type=int, default=25,
                        help="Held-out validation samples per client.")
    parser.add_argument("--s1_dir", type=str, required=True, help="Sentinel-1 GeoTIFF directory.")
    parser.add_argument("--s2_dir", type=str, required=True, help="Sentinel-2 GeoTIFF directory.")
    parser.add_argument("--s2_bands", type=str, default="rs", choices=("rs", "all"),
                        help="S2 bands read from disk ('rs' = 10 bands, no B01/B09). Must match the "
                             "centralized baseline.")
    parser.add_argument("--countries", type=str, default=None,
                        help="Optional global comma-separated country filter applied before partitioning.")
    parser.add_argument("--img_size", type=int, default=120, help="Image resolution.")
    parser.add_argument("--splits", type=str, default="train,validation",
                        help="Annotation splits to train on. 'bench' (held-out benchmark) is rejected.")
    parser.add_argument("--seed", type=int, default=42, help="Partition and train/validation split seed.")
    parser.add_argument("--hf_path", type=str, default=None,
                        help="Override annotation source (HF dataset id or local HF dataset dir).")
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_MODEL_NAME_OR_PATH, help="HuggingFace model ID or local path.")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Optional cap on local steps per round (smoke tests). Default: one epoch over "
                             "the round's data slice.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Peak learning rate (centralized control uses 1e-4). "
                             "LR policy selected by --lr_schedule (see client.py _build_training_args()).")
    parser.add_argument("--lr_schedule", type=str, default="global_cosine",
                        choices=("sawtooth", "constant", "global_cosine"),
                        help="LR policy forwarded to each client: 'global_cosine' (default, persistent optimizer + one "
                             "cosine over all rounds), 'constant' (flat per round, warmup in round 0 only), "
                             "'sawtooth' (fresh cosine with warmup every round).")
    parser.add_argument("--per_device_train_batch_size", type=int, default=2, help="Training batch size.")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2, help="Evaluation batch size.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--global_lora_rank", type=int, default=8, help="Server-side LoRA bank rank.")
    parser.add_argument("--aggregator", type=str, default="naive", choices=("naive", "hlora"),
                        help="Server-side LoRA aggregation: 'naive' = average B/A factors directly "
                             "(avg(B)·avg(A)); 'hlora' = aggregate the BA product in factor space then "
                             "re-factorize (recover avg(B·A), preserving low-rank interference).")
    parser.add_argument("--reset_optimizer_state", type=str, default="auto", choices=("auto", "always", "never"),
                        help="Forwarded to clients (global_cosine only): clear the persistent Adam state each round. "
                             "'auto' = only with --aggregator hlora.")
    parser.add_argument("--site_lora_ranks", type=str, default=None,
                        help="Comma-separated local LoRA ranks per site. Default: every site uses "
                             "--global_lora_rank.")
    parser.add_argument("--workspace", type=str, default="/tmp/nvflare/simulation", help="Simulation workspace root.")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Per-round checkpoints (default: <workspace>/<job_name>-checkpoints).")
    parser.add_argument("--metrics_dir", type=str, default=None,
                        help="Per-client metrics CSV (default: <workspace>/<job_name>-metrics).")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in --checkpoint_dir.")
    parser.add_argument("--resume_from", type=str, default=None, help="Resume from this specific global-model checkpoint file.")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"), help="Device for client training.")
    parser.add_argument("--use_bf16", action="store_true", help="Use bfloat16 on GPU.")
    parser.add_argument("--use_fp16", action="store_true", help="Use float16 on GPU.")
    parser.add_argument("--gradient_checkpointing", action="store_true", help="Use gradient checkpointing.")
    parser.add_argument("--gpu_config", type=str, default="", help="Simulator GPU mapping, e.g. '0,1,2,3,4' (one GPU per client).")
    parser.add_argument("--dataloader_num_workers", type=int, default=0,
                        help="Dataloader worker processes per client (0 = main process).")
    parser.add_argument("--score_mode", type=str, default="threshold", choices=("threshold", "bleu", "miou"),
                        help="Per-round validation scoring mode (see eval_utils.evaluate_task_accuracy).")
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="Max tokens generated per eval sample.")
    parser.add_argument("--client_stall_timeout", type=float, default=900.0,
                        help="Client watchdog: kill a client whose load/train/eval phase makes no progress this many seconds.")
    parser.add_argument("--client_wait_timeout", type=float, default=2700.0,
                        help="Client watchdog: kill a client that waits this long for the next global model.")
    parser.add_argument("--server_round_timeout", type=float, default=1800.0,
                        help="Server watchdog: abort the job if no round completes within this many seconds (0 = off).")
    parser.add_argument("--task", type=str, default=None,
                        choices=("binary", "mcq", "captioning", "bounding box"),
                        help="Filter to a single task type for per-task fine-tuning (paper Section 4.2). "
                             "None = all tasks (multi-task).")
    mlflow_group = parser.add_argument_group(
        "MLflow", "Optional tracking + model registry. Credentials come from MLFLOW_TRACKING_USERNAME/PASSWORD.")
    mlflow_group.add_argument("--mlflow", type=str, default="auto", choices=("auto", "on", "off"),
                              help="'auto' (default): enabled when MLFLOW_TRACKING_URI is set; 'on': fail if "
                                   "MLflow is unreachable; 'off'.")
    mlflow_group.add_argument("--mlflow_experiment", type=str,
                              default=os.environ.get("MLFLOW_EXPERIMENT_NAME", "rs-internvl-fl"),
                              help="MLflow experiment (default: $MLFLOW_EXPERIMENT_NAME or rs-internvl-fl).")
    mlflow_group.add_argument("--mlflow_run_name", type=str, default=None, help="FL run name (default: --job_name).")
    mlflow_group.add_argument("--mlflow_model_name", type=str, default=os.environ.get("MLFLOW_MODEL_NAME"),
                              help="Register the final global adapter under this model name "
                                   "(default: $MLFLOW_MODEL_NAME; unset = no registration).")
    mlflow_group.add_argument("--mlflow_client_runs", type=str, default="on", choices=("on", "off"),
                              help="One MLflow child run per site with its own per-round metrics (default on).")
    return parser.parse_args()


def _parse_site_lora_ranks(site_lora_ranks: str | None, n_clients: int, global_lora_rank: int) -> list[int]:
    if site_lora_ranks is None:
        return [global_lora_rank] * n_clients
    ranks = [int(p.strip()) for p in site_lora_ranks.split(",") if p.strip()]
    if len(ranks) != n_clients:
        raise ValueError(f"--site_lora_ranks has {len(ranks)} value(s) but --n_clients={n_clients}.")
    for rank in ranks:
        if rank <= 0 or rank > global_lora_rank:
            raise ValueError(f"Local LoRA rank {rank} must be in [1, {global_lora_rank}].")
    return ranks


def _build_train_args(args, local_lora_rank: int, work_dir: str, metrics_csv: str, base_round: int,
                      site: dict) -> str:
    """Command-line arguments for one site's client.py."""
    train_args = [
        "--model_name_or_path", args.model_name_or_path,
        "--lora_rank", str(local_lora_rank),
        "--device", args.device,
        "--work_dir", work_dir,
        "--metrics_csv", metrics_csv,
        "--base_round", str(base_round),
        # Global cosine LR schedule spans the FULL configured round count (not
        # the remaining rounds); the client offsets its schedule position by
        # --base_round when resuming, so --total_rounds must be num_rounds.
        "--total_rounds", str(args.num_rounds),
        "--stall_timeout", str(args.client_stall_timeout),
        "--wait_timeout", str(args.client_wait_timeout),
    ]
    train_args.extend([
        "--filter_column", site["filter_column"],
        "--filter_values", ",".join(site["filter_values"]),
        "--validation_size", str(args.validation_size_per_client),
        "--train_cap", str(site["train_cap"]),
        "--s1_dir", args.s1_dir,
        "--s2_dir", args.s2_dir,
        "--img_size", str(args.img_size),
        "--seed", str(args.seed),
        "--s2_bands", args.s2_bands,
        "--splits", args.splits,
    ])
    if args.hf_path:
        train_args.extend(["--hf_path", args.hf_path])
    if args.task:
        train_args.extend(["--task", args.task])
    if args.use_bf16:
        train_args.append("--use_bf16")
    if args.use_fp16:
        train_args.append("--use_fp16")
    if args.gradient_checkpointing:
        train_args.append("--gradient_checkpointing")
    if args.dataloader_num_workers > 0:
        train_args.extend(["--dataloader_num_workers", str(args.dataloader_num_workers)])
    if args.max_steps is not None:
        train_args.extend(["--max_steps", str(args.max_steps)])
    train_args.extend([
        "--learning_rate", str(args.learning_rate),
        "--lr_schedule", str(args.lr_schedule),
        "--aggregator", str(args.aggregator),
        "--reset_optimizer_state", str(args.reset_optimizer_state),
        "--per_device_train_batch_size", str(args.per_device_train_batch_size),
        "--per_device_eval_batch_size", str(args.per_device_eval_batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--score_mode", str(args.score_mode),
        "--max_new_tokens", str(args.max_new_tokens),
    ])
    return shlex.join(train_args)


def _default_checkpoint_dir(args) -> str:
    """Default checkpoint location, kept OUTSIDE the SimEnv job dir (which is wiped
    on every simulator run) so per-round checkpoints survive for --resume."""
    if args.checkpoint_dir:
        return os.path.abspath(args.checkpoint_dir)
    return os.path.join(os.path.abspath(args.workspace), f"{args.job_name}-checkpoints")


def _default_metrics_dir(args) -> str:
    if args.metrics_dir:
        return os.path.abspath(args.metrics_dir)
    return os.path.join(os.path.abspath(args.workspace), f"{args.job_name}-metrics")


def _resolve_resume(args) -> tuple[str | None, int]:
    """Return (source_checkpoint, base_round) after applying resume logic.

    ``base_round`` is the absolute round number the resumed job will run next
    (i.e. one past the last completed round), so versioned checkpoint filenames
    and metrics rows stay unique across the resumed run.
    """
    checkpoint_dir = _default_checkpoint_dir(args)
    resume_path = None
    base_round = 0

    if args.resume_from:
        resume_path = os.path.abspath(args.resume_from)
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"--resume_from checkpoint not found: {resume_path}")
    elif args.resume:
        resume_path = latest_checkpoint_path(checkpoint_dir)
        if resume_path is None:
            raise FileNotFoundError(f"No per-round checkpoint found under {checkpoint_dir} for --resume.")

    if resume_path is not None:
        state = load_round_state(checkpoint_dir)
        last_completed = int(state.get("last_completed_round", -1))
        if last_completed < 0:
            last_completed = _round_from_checkpoint_name(resume_path)
        base_round = max(0, last_completed + 1)
        print(f"Resuming from {resume_path} (next round: {base_round})")
    return resume_path, base_round


def _round_from_checkpoint_name(path: str) -> int:
    """Extract the absolute round from ``FL_global_model_round-<NNN>.pt``, or -1."""
    name = os.path.basename(path)
    marker = "FL_global_model_round-"
    if name.startswith(marker) and name.endswith(".pt"):
        try:
            return int(name[len(marker):-len(".pt")])
        except ValueError:
            return -1
    return -1


def _start_round_watchdog(checkpoint_dir: str, total_rounds: int, timeout: float) -> None:
    """Abort the run if no round completes within ``timeout`` seconds.

    The FedAvg controller blocks forever when a client hangs without delivering
    a result. This converts that indefinite stall into a bounded abort that the
    checkpoint/resume machinery then recovers from. Safe on healthy runs: the
    partition scan + first round takes well under the 30-min default, and every
    subsequent round writes a new checkpoint within ~5 min.
    """
    last_completed = -1
    last_change = time.monotonic()
    while True:
        time.sleep(60)
        try:
            state = load_round_state(checkpoint_dir)
            current = int(state.get("last_completed_round", -1))
        except (TypeError, ValueError, OSError):
            current = last_completed
        if current >= total_rounds - 1:
            return
        if current != last_completed:
            last_completed = current
            last_change = time.monotonic()
            continue
        if time.monotonic() - last_change > timeout:
            print(
                f"[watchdog] no round completed for {timeout:.0f}s "
                f"(last_completed_round={last_completed}); aborting the run to avoid an indefinite stall.",
                flush=True,
            )
            os._exit(1)


def _compute_partition(args, client_names: list[str], dump_path: str | None = None) -> dict[str, dict]:
    """Partition the annotation table and return each client's filter config.

    Whole attribute groups (countries / seasons / climate zones) are assigned to
    one client (``ben_data_utils.partition_indices``). Each client receives the
    values it owns plus its train budget and then loads exactly that subset.
    If ``dump_path`` is given, the owner map is also written there as JSON.
    """
    from ben_data_utils import partition_indices
    from data_loader import create_ben_dataset

    countries = None
    if args.countries:
        countries = [c.strip() for c in args.countries.split(",") if c.strip()]

    print(f"Computing {args.partition} partition over the full annotation table (may take a few minutes)...")
    ds = create_ben_dataset(
        countries=countries,
        s1_dir=args.s1_dir,
        s2_dir=args.s2_dir,
        debug_size=0,
        img_size=args.img_size,
        auto_download=False,
        seed=args.seed,
        hf_path=args.hf_path,
    )
    samples = args.samples if args.samples > 0 else len(ds)
    client_indices = partition_indices(
        ds, random.Random(args.seed), len(client_names), args.partition,
        samples, args.validation_size_per_client,
    )
    attr = ds.get_attribute(args.partition)

    site_config: dict[str, dict] = {}
    for site_name, idxs in zip(client_names, client_indices):
        values = sorted({attr[i] for i in idxs})
        train_cap = max(len(idxs) - args.validation_size_per_client, 0)
        site_config[site_name] = {
            "filter_column": args.partition,
            "filter_values": values,
            "train_cap": train_cap,
        }
        print(f"  {site_name}: {args.partition}={values}, samples={len(idxs)}, train_cap={train_cap}")

    if dump_path:
        import json
        os.makedirs(os.path.dirname(os.path.abspath(dump_path)) or ".", exist_ok=True)
        record = {
            "filter_column": args.partition,
            "seed": args.seed,
            "samples": samples,
            "owners": {
                site_name: cfg["filter_values"]
                for site_name, cfg in site_config.items()
            },
        }
        with open(dump_path, "w") as f:
            json.dump(record, f, indent=2, sort_keys=True)
        print(f"  [info] partition owner map -> {dump_path}")
    return site_config


def main():
    args = define_parser()
    n_clients = args.n_clients
    client_names = [f"site-{idx}" for idx in range(1, n_clients + 1)]
    site_lora_ranks = _parse_site_lora_ranks(args.site_lora_ranks, n_clients, args.global_lora_rank)

    checkpoint_dir = _default_checkpoint_dir(args)
    metrics_dir = _default_metrics_dir(args)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    resume_path, base_round = _resolve_resume(args)
    remaining_rounds = args.num_rounds - base_round
    if remaining_rounds <= 0:
        print(f"Already completed {base_round} of {args.num_rounds} rounds; nothing to do. Remove --resume to restart.")
        return
    if base_round > 0:
        print(f"Continuing: {remaining_rounds} of {args.num_rounds} rounds remain.")

    rank_summary = ", ".join(f"{name}={rank}" for name, rank in zip(client_names, site_lora_ranks))
    print(f"Client LoRA ranks: {rank_summary}")
    print(f"Checkpoints -> {checkpoint_dir}")
    print(f"Metrics    -> {metrics_dir}")

    site_config = _compute_partition(args, client_names, dump_path=os.path.join(checkpoint_dir, "partition.json"))

    per_site_config = {}
    for site_name, local_lora_rank in zip(client_names, site_lora_ranks):
        site_work_dir = os.path.join(metrics_dir, site_name)
        site_metrics_csv = os.path.join(site_work_dir, "metrics.csv")
        train_args = _build_train_args(
            args, local_lora_rank, site_work_dir, site_metrics_csv, base_round, site=site_config[site_name],
        )
        per_site_config[site_name] = {"train_args": train_args}

    model = {
        "class_path": "model.VLMLoRAModel",
        "args": {"model_name_or_path": args.model_name_or_path, "lora_rank": args.global_lora_rank},
    }
    persistor = VersionedPTFileModelPersistor(
        model={"path": "model.VLMLoRAModel",
               "args": {"model_name_or_path": args.model_name_or_path, "lora_rank": args.global_lora_rank}},
        checkpoint_dir=checkpoint_dir,
        base_round=base_round,
        source_ckpt_file_full_name=resume_path,
        allow_numpy_conversion=False,
    )

    # MLflow FL run (None when tracking is off or unreachable). The aggregator logs into it;
    # the tracking URI and credentials stay in the environment, not in the job config.
    mlflow_run = start_job_run(args, checkpoint_dir, site_config,
                               resuming=resume_path is not None, base_round=base_round)
    mlflow_kwargs = {}
    if mlflow_run:
        mlflow_kwargs = {"mlflow_run_id": mlflow_run["run_id"],
                         "mlflow_client_runs": args.mlflow_client_runs == "on"}

    if args.aggregator == "hlora":
        aggregator = HLoRAMaxRankAggregator(global_lora_rank=args.global_lora_rank, **mlflow_kwargs)
    else:
        aggregator = NaiveMaxRankAggregator(global_lora_rank=args.global_lora_rank, **mlflow_kwargs)

    recipe = FedAvgRecipe(
        name=args.job_name,
        min_clients=n_clients,
        num_rounds=remaining_rounds,
        model=model,
        train_script="src/client.py",
        aggregator=aggregator,
        model_persistor=persistor,
        launch_external_process=True,
        server_expected_format="pytorch",
        key_metric="",
        per_site_config=per_site_config,
    )

    env = SimEnv(
        clients=client_names,
        num_threads=n_clients,
        gpu_config=args.gpu_config,
        workspace_root=os.path.abspath(args.workspace),
    )
    if args.server_round_timeout > 0:
        threading.Thread(
            target=_start_round_watchdog,
            args=(checkpoint_dir, args.num_rounds, args.server_round_timeout),
            daemon=True,
        ).start()
    try:
        run = recipe.execute(env)
        print()
        print("Job Status is:", run.get_status())
        print("Result can be found in:", run.get_result())
        print()
    finally:
        if mlflow_run:  # register the final adapter and close the MLflow runs (FAILED if rounds are missing)
            last_completed = int(load_round_state(checkpoint_dir).get("last_completed_round", -1))
            finish_job_run(
                mlflow_run, args,
                completed=last_completed >= args.num_rounds - 1,
                checkpoint_dir=checkpoint_dir,
                metrics_dir=metrics_dir,
                checkpoint_path=latest_checkpoint_path(checkpoint_dir),
                last_round=last_completed,
            )


if __name__ == "__main__":
    main()
