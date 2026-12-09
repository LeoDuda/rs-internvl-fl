# Vendored from the EOSC-ARENA WP4 `fl-mlflow` package (v0.1.0, Apache-2.0): framework-agnostic
# MLflow model-registry core. Keep in sync with upstream rather than editing here.
"""Framework-agnostic MLflow registry for federated *global* models.

The registry turns the aggregated global model of an FL job (Flower,
NVFlare, ...) into a versioned entry of the MLflow Model Registry:

* the model is logged as an artifact of an MLflow run (the FL job's run),
* a new **model version** is created under ``registered_model_name``,
* the version is tagged with FL provenance (framework, job/run id, round,
  number of clients, metrics, SHA-256 of the weights),
* aliases are moved: ``latest`` (final round), ``best`` (best monitored
  round of this job) and ``champion`` (best across *all* jobs, promoted only
  if the new metric beats the current champion).

Two ways of storing the model:

``flavor="weights"`` (default)
    Framework-agnostic. Weights are stored as ``weights.npz`` inside an
    MLflow ``pyfunc`` model. Works for any framework whose parameters can be
    expressed as named numpy arrays (PyTorch, TF/Keras, JAX, XGBoost trees
    excluded). Load them back with :func:`load_global_weights`.

``flavor="pytorch" | "tensorflow" | "keras" | "sklearn" | ...``
    A native MLflow flavor. You pass ``model_builder(weights) -> model`` which
    rebuilds the framework model from the aggregated weights; the model is
    then logged with ``mlflow.<flavor>.log_model`` so it can be served
    directly (e.g. by the AI4EOSC inference platform / ``mlflow models serve``).
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import importlib
import json
import logging
import math
import numbers
import os
import tempfile
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

WeightsLike = Union[Mapping[str, Any], Sequence[Any]]
ModelBuilder = Callable[[Mapping[str, np.ndarray]], Any]
# artifacts_fn(weights, tmp_dir) -> {artifact_name: local_path}; extra files stored with the model
ArtifactsFn = Callable[[Mapping[str, np.ndarray], str], Mapping[str, str]]

WEIGHTS_FILE = "weights.npz"
_NAMES_KEY = "__param_names__"

# Tag keys written on every model version
TAG_FRAMEWORK = "fl.framework"
TAG_FRAMEWORK_VERSION = "fl.framework_version"
TAG_JOB_ID = "fl.job_id"
TAG_ROUND = "fl.round"
TAG_NUM_ROUNDS = "fl.num_rounds"
TAG_KIND = "fl.kind"  # final | best | round
TAG_NUM_CLIENTS = "fl.num_clients"
TAG_STRATEGY = "fl.strategy"
TAG_WEIGHTS_SHA = "fl.weights_sha256"
TAG_NUM_PARAMS = "fl.num_parameters"
TAG_MONITOR = "fl.monitor_metric"
METRIC_TAG_PREFIX = "metric."


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def to_numpy_weights(weights: WeightsLike) -> "dict[str, np.ndarray]":
    """Normalise weights (dict or list of numpy arrays / torch / tf tensors)."""
    if isinstance(weights, Mapping):
        items: Iterable = weights.items()
    elif isinstance(weights, (list, tuple)):
        items = ((f"param_{i}", w) for i, w in enumerate(weights))
    else:
        raise TypeError(f"Unsupported weights container: {type(weights)!r}")

    out: "dict[str, np.ndarray]" = {}
    for name, value in items:
        if hasattr(value, "detach"):  # torch.Tensor
            value = value.detach().cpu()
            if str(getattr(value, "dtype", "")) == "torch.bfloat16":  # numpy has no bfloat16
                value = value.float()
            value = value.numpy()
        elif not isinstance(value, np.ndarray) and hasattr(value, "numpy"):
            value = value.numpy()  # tf.Tensor / flwr Array
        out[str(name)] = np.asarray(value)
    return out


def weights_sha256(weights: Mapping[str, np.ndarray]) -> str:
    """Deterministic fingerprint of a set of weights (provenance)."""
    h = hashlib.sha256()
    for name in weights:
        arr = np.ascontiguousarray(weights[name])
        h.update(name.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def scalar_metrics(metrics: Optional[Mapping[str, Any]], prefix: str = "") -> "dict[str, float]":
    """Keep only finite scalar metrics, optionally prefixed."""
    out: "dict[str, float]" = {}
    for key, value in (metrics or {}).items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, numbers.Number) and not isinstance(value, complex):
            value = float(value)
            if math.isfinite(value):
                out[f"{prefix}{key}"] = value
    return out


def is_better(new: float, old: Optional[float], mode: str) -> bool:
    if old is None:
        return True
    if mode not in ("min", "max"):
        raise ValueError("mode must be 'min' or 'max'")
    return new < old if mode == "min" else new > old


def resolve_callable(spec: Union[str, Callable, None]) -> Optional[Callable]:
    """Accept a callable or a dotted path ``pkg.module.func`` (JSON configs)."""
    if spec is None or callable(spec):
        return spec
    module_name, _, attr = str(spec).rpartition(".")
    if not module_name:
        raise ValueError(f"'{spec}' is not a dotted path 'module.attr'")
    return getattr(importlib.import_module(module_name), attr)


def pytorch_model_builder(factory: Union[str, Callable[..., Any]], **factory_kwargs) -> ModelBuilder:
    """Builder for ``flavor="pytorch"``: ``factory(**kwargs)`` + ``load_state_dict``."""
    factory_fn = resolve_callable(factory)

    def build(weights: Mapping[str, np.ndarray]):
        import torch

        model = factory_fn(**factory_kwargs)
        state = {k: torch.as_tensor(np.array(v)) for k, v in weights.items()}
        model.load_state_dict(state)
        model.eval()
        return model

    return build


def _mlflow_major() -> int:
    import mlflow

    try:
        return int(str(mlflow.__version__).split(".")[0])
    except ValueError:  # dev builds
        return 3


def _model_path_kwarg(path: str) -> "dict[str, str]":
    """MLflow 3 renamed ``artifact_path`` -> ``name`` in ``log_model``."""
    return {"name": path} if _mlflow_major() >= 3 else {"artifact_path": path}


def save_weights_npz(weights: Mapping[str, np.ndarray], path: str) -> None:
    names = list(weights)
    arrays = {f"p{i}": np.asarray(weights[n]) for i, n in enumerate(names)}
    np.savez(path, **{_NAMES_KEY: np.array(names, dtype=str)}, **arrays)


def read_weights_npz(path: str) -> "dict[str, np.ndarray]":
    with np.load(path, allow_pickle=False) as data:
        names = [str(n) for n in data[_NAMES_KEY]]
        return {n: data[f"p{i}"] for i, n in enumerate(names)}


def load_global_weights(model_uri: str) -> "dict[str, np.ndarray]":
    """Download a ``flavor="weights"`` global model and return its arrays.

    ``model_uri`` can be any MLflow model URI, e.g.
    ``models:/eosc-arena-uc3@champion``, ``models:/my-model/4`` or
    ``runs:/<run_id>/global_model``. Only ``mlflow`` + ``numpy`` are needed,
    so clients can warm-start from the registry without installing this
    package's FL dependencies.
    """
    import mlflow

    local_dir = mlflow.artifacts.download_artifacts(artifact_uri=model_uri)
    matches = glob.glob(os.path.join(local_dir, "**", WEIGHTS_FILE), recursive=True)
    if not matches:
        raise FileNotFoundError(
            f"No {WEIGHTS_FILE} under {model_uri}; was it logged with flavor='weights'?"
        )
    return read_weights_npz(matches[0])


def _weights_python_model():
    """Create the pyfunc wrapper lazily so importing this module never needs mlflow."""
    import mlflow.pyfunc

    class FLGlobalWeightsModel(mlflow.pyfunc.PythonModel):
        """Container for aggregated FL weights. ``predict`` returns a parameter summary."""

        def load_context(self, context):
            self.weights = read_weights_npz(context.artifacts["weights"])

        def predict(self, context, model_input, params=None):
            return [
                {"name": n, "shape": list(a.shape), "dtype": str(a.dtype)}
                for n, a in self.weights.items()
            ]

    return FLGlobalWeightsModel()


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
class GlobalModelRegistry:
    """Register FL global models as MLflow Model Registry versions.

    Parameters
    ----------
    registered_model_name:
        Name in the MLflow Model Registry (e.g. ``"eosc-arena-uc3-lung-ct"``).
    flavor:
        ``"weights"`` (framework agnostic) or an MLflow flavor module name.
    model_builder:
        Required for non-``weights`` flavors: ``builder(weights_dict) -> model``.
        A dotted path string is accepted (useful in NVFlare JSON configs).
    artifact_name:
        Prefix of the model path inside the run (default ``global_model``); each
        registration uses ``<prefix>_<kind>_round<N>``, e.g. ``global_model_final_round10``.
    description:
        Description set on the registered model when it is first created.
    champion_alias:
        Alias moved to a version only when its monitored metric beats the
        current holder. ``None`` disables champion promotion.
    log_model_kwargs:
        Extra kwargs for ``log_model`` (e.g. ``signature``, ``pip_requirements``).
    artifacts_fn:
        Only for ``flavor="weights"``: ``fn(weights, tmp_dir) -> {name: path}``
        writing extra files/dirs stored inside the registered model, e.g. a
        Hugging Face PEFT adapter, or a copy of the original checkpoint file.
    """

    def __init__(
        self,
        registered_model_name: str,
        flavor: str = "weights",
        model_builder: Union[ModelBuilder, str, None] = None,
        artifact_name: str = "global_model",
        description: Optional[str] = None,
        champion_alias: Optional[str] = "champion",
        log_model_kwargs: Optional[Mapping[str, Any]] = None,
        tracking_uri: Optional[str] = None,
        artifacts_fn: Optional[ArtifactsFn] = None,
    ):
        if not registered_model_name:
            raise ValueError("registered_model_name is required")
        self.registered_model_name = registered_model_name
        self.flavor = flavor
        self.model_builder = resolve_callable(model_builder)
        if flavor != "weights" and self.model_builder is None:
            raise ValueError(f"flavor='{flavor}' needs a model_builder(weights) -> model")
        self.artifact_name = artifact_name
        self.description = description
        self.champion_alias = champion_alias
        self.log_model_kwargs = dict(log_model_kwargs or {})
        self.tracking_uri = tracking_uri
        self.artifacts_fn = artifacts_fn

    # ---------------------------------------------------------------- client
    def _client(self):
        from mlflow import MlflowClient

        return MlflowClient(tracking_uri=self.tracking_uri) if self.tracking_uri else MlflowClient()

    @contextlib.contextmanager
    def _run(self, run_id: Optional[str]):
        """Use the active run, resume ``run_id``, or start a new run."""
        import mlflow

        if self.tracking_uri:
            mlflow.set_tracking_uri(self.tracking_uri)
        active = mlflow.active_run()
        if active is not None and (run_id is None or active.info.run_id == run_id):
            yield active
            return
        with mlflow.start_run(run_id=run_id, nested=active is not None) as run:
            yield run

    # ------------------------------------------------------------------ log
    def _log_model(self, weights: Mapping[str, np.ndarray], model: Any, artifact_path: str) -> str:
        import mlflow

        kwargs = dict(self.log_model_kwargs)
        kwargs.update(_model_path_kwarg(artifact_path))

        if self.flavor == "weights":
            import mlflow.pyfunc

            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, WEIGHTS_FILE)
                save_weights_npz(weights, path)
                artifacts = {"weights": path}
                if self.artifacts_fn is not None:
                    extra_dir = os.path.join(tmp, "extra")
                    os.makedirs(extra_dir, exist_ok=True)
                    artifacts.update(self.artifacts_fn(weights, extra_dir) or {})
                kwargs.setdefault("pip_requirements", ["mlflow", "numpy"])
                info = mlflow.pyfunc.log_model(
                    python_model=_weights_python_model(),
                    artifacts=artifacts,
                    **kwargs,
                )
        else:
            flavor_module = importlib.import_module(f"mlflow.{self.flavor}")
            if model is None:
                model = self.model_builder(weights)
            info = flavor_module.log_model(model, **kwargs)
        return info.model_uri

    # ------------------------------------------------------------- register
    def register(
        self,
        *,
        weights: Optional[WeightsLike] = None,
        model: Any = None,
        fl_framework: str,
        run_id: Optional[str] = None,
        round_num: Optional[int] = None,
        num_rounds: Optional[int] = None,
        kind: str = "final",
        metrics: Optional[Mapping[str, Any]] = None,
        aliases: Sequence[str] = (),
        tags: Optional[Mapping[str, Any]] = None,
        description: Optional[str] = None,
    ):
        """Log the global model into ``run_id`` and create a registry version.

        Returns the ``mlflow.entities.model_registry.ModelVersion``.
        """
        if weights is None and model is None:
            raise ValueError("Provide weights and/or model")
        np_weights = to_numpy_weights(weights) if weights is not None else {}

        version_tags: "dict[str, str]" = {TAG_FRAMEWORK: fl_framework, TAG_KIND: kind}
        if np_weights:
            version_tags[TAG_WEIGHTS_SHA] = weights_sha256(np_weights)
            version_tags[TAG_NUM_PARAMS] = str(int(sum(a.size for a in np_weights.values())))
        if round_num is not None:
            version_tags[TAG_ROUND] = str(round_num)
        if num_rounds is not None:
            version_tags[TAG_NUM_ROUNDS] = str(num_rounds)
        for key, value in scalar_metrics(metrics).items():
            version_tags[f"{METRIC_TAG_PREFIX}{key}"] = repr(value)
        for key, value in (tags or {}).items():
            if value is not None:
                version_tags[str(key)] = str(value)

        import mlflow

        with self._run(run_id) as run:
            # one artifact path per registered model: several versions can come from one run
            # (final + best, or every N rounds) and must not overwrite each other in MLflow 2.x
            artifact_path = f"{self.artifact_name}_{kind}" + (f"_round{round_num}" if round_num is not None else "")
            model_uri = self._log_model(np_weights, model, artifact_path)
            mv = mlflow.register_model(model_uri, self.registered_model_name)
            logger.debug("Logged %s in run %s", model_uri, run.info.run_id)

        client = self._client()
        for key, value in version_tags.items():
            client.set_model_version_tag(self.registered_model_name, mv.version, key, value)
        if description:
            client.update_model_version(self.registered_model_name, mv.version, description=description)
        if self.description:
            with contextlib.suppress(Exception):
                current = client.get_registered_model(self.registered_model_name)
                if not getattr(current, "description", None):
                    client.update_registered_model(self.registered_model_name, description=self.description)
        for alias in aliases:
            client.set_registered_model_alias(self.registered_model_name, alias, mv.version)

        logger.info(
            "Registered %s v%s (kind=%s, round=%s, aliases=%s)",
            self.registered_model_name, mv.version, kind, round_num, list(aliases),
        )
        return mv

    # ------------------------------------------------------------- champion
    def promote_champion(self, version: Union[str, int], metric_key: str, metric_value: float,
                         mode: str = "min") -> bool:
        """Move ``champion_alias`` to ``version`` if it beats the current champion.

        The comparison uses the ``metric.<metric_key>`` tag of the current
        champion version, so it works across jobs, frameworks and sites.
        """
        if not self.champion_alias:
            return False
        client = self._client()
        current_value = None
        try:
            current = client.get_model_version_by_alias(self.registered_model_name, self.champion_alias)
            raw = (current.tags or {}).get(f"{METRIC_TAG_PREFIX}{metric_key}")
            current_value = float(raw) if raw is not None else None
            if str(current.version) == str(version):
                return True
        except Exception:  # no champion yet (MlflowException RESOURCE_DOES_NOT_EXIST)
            current_value = None

        if not is_better(float(metric_value), current_value, mode):
            logger.info("v%s (%s=%s) does not beat champion (%s); alias unchanged",
                        version, metric_key, metric_value, current_value)
            return False
        client.set_registered_model_alias(self.registered_model_name, self.champion_alias, str(version))
        client.set_model_version_tag(self.registered_model_name, str(version), TAG_MONITOR,
                                     f"{metric_key}:{mode}")
        logger.info("Promoted v%s to '%s' (%s=%s, previous=%s)", version, self.champion_alias,
                    metric_key, metric_value, current_value)
        return True

    @staticmethod
    def log_provenance(provenance: Mapping[str, Any], run_id: Optional[str] = None,
                       artifact_file: str = "fl_provenance.json") -> None:
        """Store a JSON provenance record (rounds, participants, hashes) in the run."""
        import mlflow

        if run_id is None:
            mlflow.log_dict(dict(provenance), artifact_file)
        else:
            from mlflow import MlflowClient

            MlflowClient().log_text(run_id, json.dumps(provenance, indent=2, default=str), artifact_file)
