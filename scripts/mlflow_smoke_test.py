#!/usr/bin/env python3
"""
MLflow smoke test for rs-internvl-fl with FAKE data and a FAKE LoRA adapter.

No BigEarthNet, no InternVL, no GPU, no NVFlare simulator. It drives the real server-side
code path of a federated run, round by round:

    mlflow_tracking.start_job_run            -> FL run (+ params, partition)
    NaiveMaxRankAggregator / HLoRA           -> accept_model() per site  -> site child runs
                                             -> aggregate_model() / round -> aggregated metrics
    per-round FL_global_model_round-NNN.pt, round_state.json, per-site metrics.csv
    mlflow_tracking.finish_job_run           -> artifacts, model registry, close runs

Not covered: the NVFlare transport between clients and server (test that with a short real job).

Needs only torch, nvflare and mlflow (no GPU). Usage, from the repository root:
    export MLFLOW_TRACKING_URI=https://mlflow.cloud.ai4eosc.eu   # + MLFLOW_TRACKING_USERNAME/PASSWORD
    export PYTHONPATH=src
    python scripts/mlflow_smoke_test.py --rounds 5 --sites 4 --fresh \
        --experiment rs-internvl-fl-smoke --model-name rs-internvl-fl-smoke-test --sleep 5

    # failure + resume (like a SLURM kill, then resubmitting with --resume):
    python scripts/mlflow_smoke_test.py --rounds 5 --crash-after 2 --fresh --run-name smoke_resume_test
    python scripts/mlflow_smoke_test.py --rounds 5 --resume --run-name smoke_resume_test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import time
from types import SimpleNamespace

COUNTRIES = ["Austria", "Belgium", "Finland", "Ireland", "Lithuania", "Portugal", "Serbia", "Switzerland"]
CSV_COLUMNS = ["round", "client", "train_loss", "eval_loss", "acc_overall", "acc_binary", "acc_mcq",
               "acc_captioning", "acc_bounding_box", "num_examples", "lora_rank"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--sites", type=int, default=4)
    p.add_argument("--aggregator", default="naive", choices=("naive", "hlora"))
    p.add_argument("--rank", type=int, default=8, help="LoRA rank of the fake adapter")
    p.add_argument("--layers", type=int, default=4, help="fake LoRA layers (q_proj + v_proj each)")
    p.add_argument("--workdir", default="/tmp/rs-internvl-fl-smoke")
    p.add_argument("--run-name", default="smoke_fl_all_naive")
    p.add_argument("--experiment", default=os.environ.get("MLFLOW_EXPERIMENT_NAME", "rs-internvl-fl-smoke"))
    p.add_argument("--model-name", default=os.environ.get("MLFLOW_MODEL_NAME"),
                   help="register the final adapter under this name (default: $MLFLOW_MODEL_NAME; unset = no)")
    p.add_argument("--client-runs", default="on", choices=("on", "off"))
    p.add_argument("--crash-after", type=int, default=-1,
                   help="simulate a hard kill right after this round (no cleanup, like SLURM/watchdog)")
    p.add_argument("--resume", action="store_true", help="continue from round_state.json, like job.py --resume")
    p.add_argument("--fresh", action="store_true", help="delete --workdir first")
    p.add_argument("--sleep", type=float, default=0.0, help="seconds between rounds, to watch it live in the UI")
    return p.parse_args()


def fake_adapter(torch, layers: int, rank: int, d: int = 32, seed: int = 0) -> dict:
    """LoRA-like state with the same key style as VLMLoRAModel (A random, B zero, plus a projection)."""
    g = torch.Generator().manual_seed(seed)
    state = {}
    for i in range(layers):
        for proj in ("q_proj", "v_proj"):
            base = f"model.base_model.model.language_model.layers.{i}.self_attn.{proj}"
            state[f"{base}.lora_A.weight"] = torch.randn(rank, d, generator=g) * 0.02
            state[f"{base}.lora_B.weight"] = torch.zeros(d, rank)
    state["model.base_model.model.s1_projection.modules_to_save.default.weight"] = torch.randn(d, d, generator=g) * 0.02
    return state


def local_update(torch, global_state: dict, site_idx: int, rnd: int) -> dict:
    g = torch.Generator().manual_seed(1000 * rnd + site_idx)
    return {k: v + 0.01 * torch.randn(v.shape, generator=g) for k, v in global_state.items()}


def fake_metrics(site_idx: int, rnd: int, rng: random.Random) -> dict:
    """Plausible, slightly different curves per site (non-IID)."""
    offset = 0.15 * site_idx
    loss = 2.4 * math.exp(-0.35 * rnd) + 0.6 + offset + rng.uniform(-0.05, 0.05)
    eval_loss = loss + 0.1 + rng.uniform(-0.03, 0.03)
    acc = lambda base, speed: round(min(0.98, base + (0.9 - base) * (1 - math.exp(-speed * (rnd + 1))) - 0.03 * site_idx), 4)  # noqa: E731
    m = {
        "loss": loss, "eval_loss": eval_loss, "neg_eval_loss": -eval_loss,
        "acc_binary": acc(0.55, 0.5), "acc_mcq": acc(0.30, 0.4),
        "acc_captioning": acc(0.10, 0.3), "acc_bounding_box": acc(0.05, 0.25),
        "train_runtime_sec": 300 + 40 * site_idx + rng.uniform(-10, 10),
        "round_runtime_sec": 380 + 40 * site_idx + rng.uniform(-10, 10),
    }
    m["acc_overall"] = round(sum(m[k] for k in ("acc_binary", "acc_mcq", "acc_captioning", "acc_bounding_box")) / 4, 4)
    return m


def append_csv(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    args = parse_args()
    import torch
    from checkpointing import latest_checkpoint_path, load_round_state, save_round_state
    from custom_aggregators import HLoRAMaxRankAggregator, NaiveMaxRankAggregator
    from mlflow_tracking import finish_job_run, start_job_run
    from nvflare.app_common.abstract.fl_model import FLModel, ParamsType

    if args.fresh and os.path.isdir(args.workdir):
        shutil.rmtree(args.workdir)
    ckpt_dir = os.path.join(args.workdir, "checkpoints")
    metrics_dir = os.path.join(args.workdir, "metrics")
    os.makedirs(ckpt_dir, exist_ok=True)

    sites = [f"site-{i}" for i in range(1, args.sites + 1)]
    site_config = {s: {"filter_column": "country", "filter_values": COUNTRIES[i::args.sites], "train_cap": 400 + 100 * i}
                   for i, s in enumerate(sites)}
    with open(os.path.join(ckpt_dir, "partition.json"), "w") as f:
        json.dump({"filter_column": "country", "owners": {s: c["filter_values"] for s, c in site_config.items()}}, f, indent=2)

    # same attribute names job.py's argparse namespace has (they become MLflow params/tags)
    job_args = SimpleNamespace(
        job_name=args.run_name, mlflow="on", mlflow_experiment=args.experiment, mlflow_run_name=args.run_name,
        mlflow_model_name=args.model_name, mlflow_client_runs=args.client_runs,
        n_clients=args.sites, num_rounds=args.rounds, partition="country", aggregator=args.aggregator, task=None,
        model_name_or_path="FAKE/smoke-test-adapter", global_lora_rank=args.rank, learning_rate=1e-4,
        lr_schedule="global_cosine", samples=0, seed=42, smoke_test=True,
    )

    base_round, global_state = 0, None
    if args.resume:
        last = int(load_round_state(ckpt_dir).get("last_completed_round", -1))
        path = latest_checkpoint_path(ckpt_dir)
        if path is None:
            raise SystemExit("--resume: no checkpoint found; run without --resume first")
        global_state = torch.load(path, map_location="cpu")["model"]
        base_round = last + 1
        print(f"resuming after round {last} from {path}")
    if global_state is None:
        global_state = fake_adapter(torch, args.layers, args.rank)

    info = start_job_run(job_args, ckpt_dir, site_config, resuming=args.resume, base_round=base_round)
    kwargs = {"mlflow_run_id": info["run_id"], "mlflow_client_runs": args.client_runs == "on"} if info else {}
    Aggregator = HLoRAMaxRankAggregator if args.aggregator == "hlora" else NaiveMaxRankAggregator
    agg = Aggregator(global_lora_rank=args.rank, **kwargs)

    rng = random.Random(7)
    for rnd in range(base_round, args.rounds):
        for i, site in enumerate(sites):
            n = 400 + 100 * i
            m = fake_metrics(i, rnd, rng)
            agg.accept_model(FLModel(params=local_update(torch, global_state, i, rnd), params_type=ParamsType.FULL,
                                     metrics=m, meta={"num_examples": n, "site_name": site, "round": rnd}))
            append_csv(os.path.join(metrics_dir, site, "metrics.csv"),
                       {**m, "round": rnd, "client": site, "train_loss": m["loss"], "num_examples": n, "lora_rank": args.rank})
        out = agg.aggregate_model()
        agg.reset_stats()
        global_state = out.params
        ckpt = os.path.join(ckpt_dir, f"FL_global_model_round-{rnd:03d}.pt")
        torch.save({"model": global_state}, ckpt)
        save_round_state(ckpt_dir, {"last_completed_round": rnd, "checkpoint": os.path.basename(ckpt)})
        print(f"round {rnd}: aggregated loss={out.metrics['loss']:.3f} eval_loss={out.metrics['eval_loss']:.3f} "
              f"acc_overall={out.metrics['acc_overall']:.3f}  -> {os.path.basename(ckpt)}", flush=True)
        if rnd == args.crash_after:
            print(f"simulated hard kill after round {rnd} (no cleanup). Re-run with --resume to continue.", flush=True)
            os._exit(1)
        time.sleep(args.sleep)

    last = int(load_round_state(ckpt_dir).get("last_completed_round", -1))
    finish_job_run(info, job_args, completed=last >= args.rounds - 1, checkpoint_dir=ckpt_dir,
                   metrics_dir=metrics_dir, checkpoint_path=latest_checkpoint_path(ckpt_dir), last_round=last)
    if info:
        print(f"\nDone. In MLflow: experiment '{args.experiment}', run '{args.run_name}' "
              f"(expand it for {', '.join(sites)})" + (f"; model '{args.model_name}'" if args.model_name else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
