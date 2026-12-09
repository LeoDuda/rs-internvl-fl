"""
Optional MLflow experiment tracking and model registry for the federated runs.

Enabled when ``MLFLOW_TRACKING_URI`` is set (or ``job.py --mlflow on``). Credentials
(``MLFLOW_TRACKING_USERNAME`` / ``MLFLOW_TRACKING_PASSWORD``) are read by MLflow from the
environment and are never written into the NVFlare job config.

Layout in MLflow (one experiment, ``--mlflow_experiment``):

- **FL run** (parent, named after the job): all job settings as parameters, the
  *aggregated* client metrics per round (``loss``, ``eval_loss``, ``acc_*``, weighted by
  ``num_examples``, as computed by the server aggregator) and ``num_clients``; at the end
  the per-site metrics CSVs, ``partition.json`` and ``round_state.json`` as artifacts.
- **One child run per site** (``<FL run>/site-1``, ...): that site's metrics per round, under
  the *same* metric names as the aggregates, so sites can be compared with MLflow's
  Compare view (tick the child runs, and the parent for the aggregate).
- **Model registry** (``--mlflow_model_name``): the final global adapter is registered as a
  new model version with aliases ``latest`` and, if its aggregated ``eval_loss`` beats the
  current holder, ``champion``. The version contains the original checkpoint file
  (``global_adapter/FL_global_model_round-NNN.pt``, loadable by ``run_heldout_eval.py`` and
  ``merge_adapters.py``) plus a framework-agnostic ``weights.npz``.

All logging happens on the server: clients only send their metrics with the model update,
as they already do, and never contact MLflow. Every MLflow call is guarded: a tracking
failure is logged and never stops training.

A resumed job (``--resume``) continues the same FL run (its id is stored in
``<checkpoint_dir>/mlflow_run.json``) and the same child runs.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from numbers import Real
from typing import Any, Mapping

logger = logging.getLogger(__name__)

RUN_STATE_FILE = "mlflow_run.json"
_PARENT_TAG = "mlflow.parentRunId"
_SITE_TAG = "fl.site"


def _client(tracking_uri: str | None = None):
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=tracking_uri) if tracking_uri else MlflowClient()


def finite_scalars(metrics: Mapping[str, Any] | None) -> dict[str, float]:
    """Keep finite real-valued metrics (drops None, NaN, strings, lists)."""
    out = {}
    for key, value in (metrics or {}).items():
        if isinstance(value, bool) or not isinstance(value, Real):
            continue
        value = float(value)
        if math.isfinite(value):
            out[str(key)] = value
    return out


def _log_metrics(client, run_id: str, metrics: Mapping[str, float], step: int) -> None:
    from mlflow.entities import Metric

    if not metrics:
        return
    ts = int(time.time() * 1000)
    client.log_batch(run_id, metrics=[Metric(key, value, ts, int(step)) for key, value in metrics.items()])


# --------------------------------------------------------------------------- server side
class ServerMLflowLogger:
    """Logs client and aggregated metrics from inside the NVFlare server aggregator."""

    def __init__(self, run_id: str, tracking_uri: str | None = None, client_runs: bool = True):
        self.run_id = run_id
        self.tracking_uri = tracking_uri
        self.client_runs = client_runs
        self._children: dict[str, str] = {}
        self._parent_info = None
        self._warned = False

    def _warn(self, what: str, err: Exception) -> None:
        if not self._warned:  # one warning is enough; training goes on
            logger.warning("MLflow %s failed (%s); continuing without it for this call", what, err)
            print(f"[mlflow] warning: {what} failed: {err}", flush=True)
            self._warned = True

    def _parent(self, client):
        if self._parent_info is None:
            self._parent_info = client.get_run(self.run_id).info
        return self._parent_info

    def _child_run(self, client, site: str) -> str:
        if site in self._children:
            return self._children[site]
        parent = self._parent(client)
        # reuse the site's child run of an earlier (resumed) job
        existing = client.search_runs(
            [parent.experiment_id], filter_string=f"tags.{_PARENT_TAG} = '{self.run_id}'", max_results=1000)
        for run in existing:
            if (run.data.tags or {}).get(_SITE_TAG) == site:
                self._children[site] = run.info.run_id
                if run.info.status != "RUNNING":
                    client.update_run(run.info.run_id, status="RUNNING")
                return run.info.run_id
        run = client.create_run(
            parent.experiment_id,
            run_name=f"{parent.run_name or self.run_id[:8]}/{site}",
            tags={_PARENT_TAG: self.run_id, _SITE_TAG: site, "fl.role": "client", "fl.framework": "nvflare"},
        )
        self._children[site] = run.info.run_id
        return run.info.run_id

    def log_client(self, site: str, round_num: int, metrics: Mapping[str, Any] | None, num_examples: float) -> None:
        """One site's metrics for one round, into that site's child run."""
        if not self.client_runs:
            return
        try:
            client = _client(self.tracking_uri)
            values = finite_scalars(metrics)
            values["num_examples"] = float(num_examples)
            _log_metrics(client, self._child_run(client, site), values, round_num)
        except Exception as err:  # never break aggregation
            self._warn(f"logging metrics of {site}", err)

    def log_aggregate(self, round_num: int, metrics: Mapping[str, Any] | None, num_clients: int) -> None:
        """Aggregated metrics of one round, into the FL (parent) run."""
        try:
            values = finite_scalars(metrics)
            values["num_clients"] = float(num_clients)
            _log_metrics(_client(self.tracking_uri), self.run_id, values, round_num)
        except Exception as err:
            self._warn("logging aggregated metrics", err)


# --------------------------------------------------------------------------- job side
def tracking_enabled(mode: str) -> bool:
    return mode == "on" or (mode == "auto" and bool(os.environ.get("MLFLOW_TRACKING_URI")))


def _scalar_params(values: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    out = {}
    for key, value in values.items():
        if isinstance(value, (bool, int, float, str)) and value != "":
            out[f"{prefix}{key}"] = str(value)[:500]
    return out


def start_job_run(args, checkpoint_dir: str, site_config: Mapping[str, Mapping[str, Any]],
                  resuming: bool, base_round: int) -> dict | None:
    """Create (or, when resuming, reopen) the FL run. Returns its info, or None if disabled/unavailable."""
    if not tracking_enabled(args.mlflow):
        print("[mlflow] disabled (set MLFLOW_TRACKING_URI or pass --mlflow on to enable)")
        return None
    try:
        from mlflow.entities import Param

        client = _client()
        state_path = os.path.join(checkpoint_dir, RUN_STATE_FILE)
        state = {}
        if resuming and os.path.isfile(state_path):
            with open(state_path) as f:
                state = json.load(f)

        if state.get("run_id"):
            run_id, experiment_id = state["run_id"], state["experiment_id"]
            client.update_run(run_id, status="RUNNING")
            client.set_tag(run_id, f"fl.resumed_at_round_{base_round}", time.strftime("%Y-%m-%dT%H:%M:%S"))
            print(f"[mlflow] resuming FL run {run_id} (next round {base_round})")
        else:
            experiment = client.get_experiment_by_name(args.mlflow_experiment)
            # create the experiment on the server so artifacts go through the tracking server
            experiment_id = experiment.experiment_id if experiment else client.create_experiment(args.mlflow_experiment)
            tags = {
                "fl.framework": "nvflare",
                "fl.role": "server",
                "fl.job_name": args.job_name,
                "fl.aggregator": args.aggregator,
                "fl.partition": args.partition,
                "fl.task": args.task or "all",
            }
            run = client.create_run(experiment_id, run_name=args.mlflow_run_name or args.job_name, tags=tags)
            run_id = run.info.run_id
            params = _scalar_params({k: v for k, v in vars(args).items() if not k.startswith("mlflow")})
            for site, cfg in site_config.items():
                params[f"site.{site}.{cfg.get('filter_column', 'values')}"] = ",".join(cfg.get("filter_values", []))[:500]
                params[f"site.{site}.train_cap"] = str(cfg.get("train_cap"))
            items = [Param(k, v) for k, v in params.items()]
            for i in range(0, len(items), 100):  # MLflow accepts at most 100 params per batch
                client.log_batch(run_id, params=items[i:i + 100])
            print(f"[mlflow] FL run {run_id} in experiment '{args.mlflow_experiment}'")

        os.makedirs(checkpoint_dir, exist_ok=True)
        with open(state_path, "w") as f:
            json.dump({"run_id": run_id, "experiment_id": experiment_id}, f, indent=2)
        return {"run_id": run_id, "experiment_id": experiment_id}
    except Exception as err:
        if args.mlflow == "on":
            raise
        print(f"[mlflow] could not start tracking ({err}); training continues without MLflow", flush=True)
        return None


def _child_run_ids(client, info: Mapping[str, str]) -> list[str]:
    runs = client.search_runs([info["experiment_id"]], filter_string=f"tags.{_PARENT_TAG} = '{info['run_id']}'",
                              max_results=1000)
    return [r.info.run_id for r in runs]


def _checkpoint_artifacts(checkpoint_path: str):
    def build(_weights, tmp_dir: str) -> dict[str, str]:
        folder = os.path.join(tmp_dir, "global_adapter")
        os.makedirs(folder, exist_ok=True)
        shutil.copy2(checkpoint_path, os.path.join(folder, os.path.basename(checkpoint_path)))
        return {"global_adapter": folder}

    return build


def register_checkpoint(info: Mapping[str, str], args, checkpoint_path: str, round_num: int,
                        metrics: Mapping[str, float]) -> None:
    """Register a global adapter checkpoint ({"model": state_dict}) as a new model version."""
    import torch

    from fl_mlflow_registry import GlobalModelRegistry

    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:  # persistor dicts may hold non-tensor train_conf entries
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    weights = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    registry = GlobalModelRegistry(
        args.mlflow_model_name,
        description="Federated RS-InternVL LoRA adapter (LoRA factors + S1/S2 projections), NVFlare FedAvg.",
        artifacts_fn=_checkpoint_artifacts(checkpoint_path),
    )
    version = registry.register(
        weights=weights,
        fl_framework="nvflare",
        run_id=info["run_id"],
        round_num=round_num,
        num_rounds=args.num_rounds,
        kind="final",
        metrics=metrics,
        aliases=["latest"],
        tags={
            "fl.job_id": args.job_name,
            "fl.aggregator": args.aggregator,
            "fl.partition": args.partition,
            "fl.task": args.task or "all",
            "fl.n_clients": args.n_clients,
            "llm.base_model": args.model_name_or_path,
            "peft.r": args.global_lora_rank,
            "fl.checkpoint": os.path.basename(checkpoint_path),
        },
    )
    print(f"[mlflow] registered {args.mlflow_model_name} v{version.version} (round {round_num})")
    if "eval_loss" in metrics:
        registry.promote_champion(version.version, "eval_loss", metrics["eval_loss"], mode="min")


def finish_job_run(info: Mapping[str, str] | None, args, completed: bool, checkpoint_dir: str,
                   metrics_dir: str, checkpoint_path: str | None, last_round: int) -> None:
    """Log artifacts, register the final adapter and close the FL run and its child runs."""
    if not info:
        return
    status = "FINISHED" if completed else "FAILED"
    try:
        client = _client()
        run_id = info["run_id"]
        for site in sorted(os.listdir(metrics_dir)) if os.path.isdir(metrics_dir) else []:
            csv_path = os.path.join(metrics_dir, site, "metrics.csv")
            if os.path.isfile(csv_path):
                client.log_artifact(run_id, csv_path, artifact_path=f"metrics/{site}")
        for name in ("partition.json", "round_state.json"):
            path = os.path.join(checkpoint_dir, name)
            if os.path.isfile(path):
                client.log_artifact(run_id, path)

        if args.mlflow_model_name and checkpoint_path and completed:
            final_metrics = finite_scalars(client.get_run(run_id).data.metrics)
            register_checkpoint(info, args, checkpoint_path, last_round, final_metrics)
        elif args.mlflow_model_name:
            print("[mlflow] run did not complete all rounds: global adapter NOT registered")
    except Exception as err:
        print(f"[mlflow] finishing the FL run failed: {err}", flush=True)
    finally:
        try:
            client = _client()
            for child in _child_run_ids(client, info):
                client.set_terminated(child, status=status)
            client.set_terminated(info["run_id"], status=status)
        except Exception as err:
            print(f"[mlflow] could not close the runs: {err}", flush=True)

