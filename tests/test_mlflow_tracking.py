"""Tests for src/mlflow_tracking.py with an in-memory MLflow stand-in (CPU, no server). Run: pytest tests"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import sys
import types
from collections import namedtuple
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


class FakeStore:
    def __init__(self):
        self.runs, self.experiments, self.ids = {}, {}, itertools.count(1)


class FakeClient:
    store: FakeStore = None

    def __init__(self, tracking_uri=None):
        self.s = FakeClient.store

    def _run(self, run_id):
        r = self.s.runs[run_id]
        return SimpleNamespace(
            info=SimpleNamespace(run_id=run_id, run_name=r["name"], experiment_id=r["exp"], status=r["status"]),
            data=SimpleNamespace(tags=dict(r["tags"]), metrics={k: v[-1][0] for k, v in r["metrics"].items()}))

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id=self.s.experiments[name]) if name in self.s.experiments else None

    def create_experiment(self, name):
        self.s.experiments[name] = str(len(self.s.experiments) + 1)
        return self.s.experiments[name]

    def create_run(self, experiment_id, run_name=None, tags=None):
        run_id = f"r{next(self.s.ids)}"
        self.s.runs[run_id] = {"name": run_name, "exp": experiment_id, "tags": dict(tags or {}), "status": "RUNNING",
                               "metrics": {}, "params": {}, "artifacts": []}
        return self._run(run_id)

    def get_run(self, run_id):
        return self._run(run_id)

    def search_runs(self, experiment_ids, filter_string="", max_results=1000):
        parent = re.search(r"mlflow\.parentRunId = '([^']+)'", filter_string).group(1)
        return [self._run(k) for k, r in self.s.runs.items()
                if r["exp"] in experiment_ids and r["tags"].get("mlflow.parentRunId") == parent]

    def update_run(self, run_id, status=None):
        self.s.runs[run_id]["status"] = status

    def set_terminated(self, run_id, status="FINISHED"):
        self.s.runs[run_id]["status"] = status

    def set_tag(self, run_id, key, value):
        self.s.runs[run_id]["tags"][key] = value

    def log_batch(self, run_id, metrics=(), params=()):
        assert len(params) <= 100, "MLflow rejects more than 100 params per batch"
        for m in metrics:
            self.s.runs[run_id]["metrics"].setdefault(m.key, []).append((m.value, m.step))
        for p in params:
            self.s.runs[run_id]["params"][p.key] = p.value

    def log_artifact(self, run_id, local_path, artifact_path=None):
        self.s.runs[run_id]["artifacts"].append((artifact_path, os.path.basename(local_path)))


@pytest.fixture
def mlflow_store(monkeypatch):
    store = FakeStore()
    FakeClient.store = store
    mlflow = types.ModuleType("mlflow")
    mlflow.MlflowClient = FakeClient
    entities = types.ModuleType("mlflow.entities")
    entities.Metric = namedtuple("Metric", "key value timestamp step")
    entities.Param = namedtuple("Param", "key value")
    mlflow.entities = entities
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.entities", entities)
    sys.modules.pop("mlflow_tracking", None)
    return store


def _args(**kw):
    base = dict(mlflow="auto", mlflow_experiment="rs-test", mlflow_run_name=None, mlflow_model_name=None,
                mlflow_client_runs="on", job_name="fl_all_naive", aggregator="naive", partition="country",
                task=None, n_clients=2, num_rounds=2, model_name_or_path="OpenGVLab/InternVL3-1B-hf",
                global_lora_rank=8, learning_rate=1e-4, s1_dir="/data/s1", resume=False)
    base.update(kw)
    return SimpleNamespace(**base)


SITES = {"site-1": {"filter_column": "country", "filter_values": ["Austria", "Portugal"], "train_cap": 100},
         "site-2": {"filter_column": "country", "filter_values": ["Finland"], "train_cap": 80}}


def test_disabled_without_tracking_uri(mlflow_store, monkeypatch, tmp_path):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    from mlflow_tracking import start_job_run

    assert start_job_run(_args(), str(tmp_path), SITES, resuming=False, base_round=0) is None
    assert mlflow_store.runs == {}


def test_start_creates_run_params_and_state(mlflow_store, monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example")
    from mlflow_tracking import RUN_STATE_FILE, start_job_run

    info = start_job_run(_args(), str(tmp_path), SITES, resuming=False, base_round=0)
    run = mlflow_store.runs[info["run_id"]]
    assert run["name"] == "fl_all_naive" and run["tags"]["fl.aggregator"] == "naive"
    assert run["params"]["num_rounds"] == "2" and run["params"]["site.site-1.country"] == "Austria,Portugal"
    assert not any(k.startswith("mlflow") for k in run["params"])
    assert json.load(open(tmp_path / RUN_STATE_FILE))["run_id"] == info["run_id"]

    # resubmitted job with --resume continues the same FL run (no params re-logged)
    again = start_job_run(_args(resume=True), str(tmp_path), SITES, resuming=True, base_round=1)
    assert again == info and len(mlflow_store.runs) == 1 and "fl.resumed_at_round_1" in run["tags"]


def test_server_logger_child_runs_and_aggregate(mlflow_store, monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example")
    from mlflow_tracking import ServerMLflowLogger, start_job_run

    info = start_job_run(_args(), str(tmp_path), SITES, resuming=False, base_round=0)
    log = ServerMLflowLogger(info["run_id"])
    for rnd in (0, 1):
        log.log_client("site-1", rnd, {"loss": 2.0 - rnd, "eval_loss": 1.5, "acc_mcq": float("nan"), "note": "x"}, 100)
        log.log_client("site-2", rnd, {"loss": 3.0 - rnd, "eval_loss": None}, 80)
        log.log_aggregate(rnd, {"loss": 2.4 - rnd}, num_clients=2)

    children = {r["tags"]["fl.site"]: r for r in mlflow_store.runs.values()
                if r["tags"].get("mlflow.parentRunId") == info["run_id"]}
    assert set(children) == {"site-1", "site-2"}
    assert children["site-1"]["name"] == "fl_all_naive/site-1"
    assert children["site-1"]["metrics"]["loss"] == [(2.0, 0), (1.0, 1)]
    assert set(children["site-1"]["metrics"]) == {"loss", "eval_loss", "num_examples"}  # NaN/str/None dropped
    parent = mlflow_store.runs[info["run_id"]]
    assert parent["metrics"]["loss"] == [(2.4, 0), (1.4, 1)] and parent["metrics"]["num_clients"][-1] == (2.0, 1)

    # a new server process after --resume reuses the existing child runs
    ServerMLflowLogger(info["run_id"]).log_client("site-1", 2, {"loss": 0.5}, 100)
    assert len(mlflow_store.runs) == 3 and children["site-1"]["metrics"]["loss"][-1] == (0.5, 2)


def test_logger_never_raises(mlflow_store):
    from mlflow_tracking import ServerMLflowLogger

    log = ServerMLflowLogger("does-not-exist")
    log.log_client("site-1", 0, {"loss": 1.0}, 10)  # unknown run -> warning only
    log.log_aggregate(0, {"loss": 1.0}, 1)


def test_finish_closes_runs_and_skips_registry_when_incomplete(mlflow_store, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example")
    from mlflow_tracking import ServerMLflowLogger, finish_job_run, start_job_run

    ckpt_dir, metrics_dir = tmp_path / "ckpt", tmp_path / "metrics"
    (metrics_dir / "site-1").mkdir(parents=True)
    (metrics_dir / "site-1" / "metrics.csv").write_text("round,client,train_loss\n0,site-1,2.0\n")
    args = _args(mlflow_model_name="rs-internvl-fl-adapter")
    info = start_job_run(args, str(ckpt_dir), SITES, resuming=False, base_round=0)
    (ckpt_dir / "round_state.json").write_text('{"last_completed_round": 0}')
    ServerMLflowLogger(info["run_id"]).log_client("site-1", 0, {"loss": 2.0}, 100)

    finish_job_run(info, args, completed=False, checkpoint_dir=str(ckpt_dir), metrics_dir=str(metrics_dir),
                   checkpoint_path=None, last_round=0)
    assert {r["status"] for r in mlflow_store.runs.values()} == {"FAILED"}
    parent = mlflow_store.runs[info["run_id"]]
    assert ("metrics/site-1", "metrics.csv") in parent["artifacts"] and (None, "round_state.json") in parent["artifacts"]
    assert "NOT registered" in capsys.readouterr().out


def test_aggregator_logs_to_mlflow(mlflow_store, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("nvflare")
    from nvflare.app_common.abstract.fl_model import FLModel, ParamsType

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.example")
    from custom_aggregators import NaiveMaxRankAggregator
    from mlflow_tracking import start_job_run

    info = start_job_run(_args(), str(tmp_path), SITES, resuming=False, base_round=0)
    agg = NaiveMaxRankAggregator(global_lora_rank=2, mlflow_run_id=info["run_id"])
    key_a, key_b = "model.layers.0.q_proj.lora_A.weight", "model.layers.0.q_proj.lora_B.weight"
    for site, n, loss in (("site-1", 30, 2.0), ("site-2", 10, 4.0)):
        agg.accept_model(FLModel(params={key_a: torch.ones(2, 3), key_b: torch.ones(4, 2)},
                                 params_type=ParamsType.FULL, metrics={"loss": loss},
                                 meta={"num_examples": n, "site_name": site, "round": 3}))
    out = agg.aggregate_model()
    assert math.isclose(out.metrics["loss"], 2.5)
    parent = mlflow_store.runs[info["run_id"]]
    assert parent["metrics"]["loss"] == [(2.5, 3)] and parent["metrics"]["num_clients"] == [(2.0, 3)]
    sites = {r["tags"]["fl.site"]: r for r in mlflow_store.runs.values() if r["tags"].get("fl.site")}
    assert sites["site-2"]["metrics"]["loss"] == [(4.0, 3)] and sites["site-2"]["metrics"]["num_examples"] == [(10.0, 3)]
