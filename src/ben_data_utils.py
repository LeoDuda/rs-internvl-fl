"""
Turn BigEarthNet.txt samples into training/eval records for RS-InternVL.

A record is the dict consumed by TRL's SFTTrainer (plus the two sensor tensors,
which ``rs_internvl.SensorDataCollator`` passes on to the model)::

    {
        "messages": [{"role": "user", "content": <prompt>},
                     {"role": "assistant", "content": <answer>}],
        "images": [<S2 true-color PIL image>],      # RGB branch (InternVL3 vision tower)
        "s1_tensor": (2, 120, 120),                 # S1 branch (VV, VH)
        "s2_tensor": (10, 120, 120),                # S2 branch (10 m + 20 m bands)
        "type": "binary" | "mcq" | "captioning" | "bounding box",
        "category": ...,
    }

Records are built lazily (``StreamingRecordDataset``) straight from the GeoTIFFs,
so nothing is preprocessed or copied to disk.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data_loader import S1_MEAN, S1_STD, S2_MEAN, S2_STD
from rs_internvl import VIT_INPUT_SIZE, prepare_s2_10m_20m_tensor, resize_for_vit


def s2_rgb_to_pil(s2_rgb: torch.Tensor) -> Image.Image:
    """Convert a normalized S2 RGB tensor (3, H, W in [-2, 2]) to a uint8 PIL image.

    De-normalizes back to surface reflectance and stretches the 2nd-98th
    percentile range to [0, 255].
    """
    raw = s2_rgb.float().permute(1, 2, 0).numpy() * np.array(
        [S2_STD["B04"], S2_STD["B03"], S2_STD["B02"]]
    ) + np.array([S2_MEAN["B04"], S2_MEAN["B03"], S2_MEAN["B02"]])
    raw = np.clip(raw, 0.0, 10000.0)

    lo, hi = np.percentile(raw, 2.0), np.percentile(raw, 98.0)
    if hi - lo < 1.0:
        hi = lo + 1.0
    img = np.clip((raw - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


def s1_to_pseudo_rgb_pil(s1: torch.Tensor) -> Image.Image:
    """Convert a normalized S1 SAR tensor (2, H, W in [-2, 2]: VV, VH) to a
    uint8 false-color PIL image: R=VV, G=VH, B=VV-VH.

    This is the standard SAR false-color composite (e.g. used for Sentinel-1
    dual-pol visualization) — VV and VH alone are both roughly grayscale, but
    their ratio/difference highlights structure (urban/water/vegetation) that
    neither band shows alone. Each channel is independently percentile-stretched
    for contrast, matching ``s2_rgb_to_pil``'s normalization style.
    """
    vv = s1[0].float().numpy() * S1_STD["VV"] + S1_MEAN["VV"]
    vh = s1[1].float().numpy() * S1_STD["VH"] + S1_MEAN["VH"]
    diff = vv - vh

    channels = []
    for arr in (vv, vh, diff):
        lo, hi = np.percentile(arr, 2.0), np.percentile(arr, 98.0)
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        channels.append(np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0))
    img = np.stack(channels, axis=-1).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


def _assert_images_differ(img_a: Image.Image, img_b: Image.Image, label: str = "") -> None:
    """Raise if two images are near-identical in grayscale (e.g. a band read
    silently fell back to another band, or the source data is all zero)."""
    a = np.asarray(img_a.convert("L"), dtype=np.float32)
    b = np.asarray(img_b.convert("L"), dtype=np.float32)
    if a.shape == b.shape and float(np.abs(a - b).mean()) < 1.0:
        suffix = f" ({label})" if label else ""
        raise RuntimeError(
            f"Two sensor images are (near-)identical{suffix}; "
            "check the S1/S2 band reads."
        )


def build_multisensor_inputs(sample: dict[str, Any]) -> dict[str, Any]:
    """RS-InternVL inputs for one dataset sample.

    Returns ``rgb_pil`` (true color, for the InternVL3 processor), ``s1_tensor``
    (2, 120, 120) and ``s2_tensor`` (10, 120, 120), normalized for the ViTs.
    """
    rgb_pil = s2_rgb_to_pil(sample["s2_rgb"])
    s1_tensor = resize_for_vit(sample["s1"], VIT_INPUT_SIZE)
    s2_full = prepare_s2_10m_20m_tensor(sample["s2_rgb"], sample["s2_extra"])
    s2_tensor = resize_for_vit(s2_full, VIT_INPUT_SIZE)
    return {"rgb_pil": rgb_pil, "s1_tensor": s1_tensor, "s2_tensor": s2_tensor}


def build_record(sample: dict[str, Any]) -> dict[str, Any]:
    """Full record (chat messages + RGB image + S1/S2 tensors) for one dataset sample."""
    ms = build_multisensor_inputs(sample)
    return {
        "messages": [
            {"role": "user", "content": sample["prompt"]},
            {"role": "assistant", "content": sample["response"]},
        ],
        "images": [ms["rgb_pil"]],
        "s1_tensor": ms["s1_tensor"],
        "s2_tensor": ms["s2_tensor"],
        "type": sample["type"],
        "category": sample.get("category"),
    }


def selftest_sensor_inputs(ds, seed: int = 0) -> None:
    """Fail fast (before a long job) if the S1 read is silently broken.

    Builds one random sample and checks that its S1 false-color image differs
    from its S2 true-color image. Run once per process, not per sample.
    """
    if len(ds) == 0:
        return
    sample = ds[random.Random(seed).randrange(len(ds))]
    _assert_images_differ(s2_rgb_to_pil(sample["s2_rgb"]), s1_to_pseudo_rgb_pil(sample["s1"]),
                          label="S1 vs S2 RGB")


class StreamingRecordDataset(Dataset):
    """Lazy dataset: builds each record on demand from the underlying BigEarthNetTXT.

    Holds only the dataset object and an index list (pre-loading the full
    train+validation split would need ~1.7 TB of RAM). DataLoader workers do the
    image I/O in parallel.
    """

    def __init__(self, ben_dataset, indices: list[int]):
        self.ben_dataset = ben_dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        return build_record(self.ben_dataset[self.indices[idx]])

    def __iter__(self):
        # TRL peeks at a sample with next(iter(dataset)); make that explicit.
        for idx in range(len(self)):
            yield self[idx]


def wrap_as_hf_dataset(streaming_ds: StreamingRecordDataset):
    """Wrap a StreamingRecordDataset as a ``datasets.Dataset`` (required by TRL >= 0.16).

    The HF dataset holds only an index column; ``set_transform`` builds the
    records lazily, so streaming behaviour is preserved. ``_record_idx`` is kept
    so a NaN-gradient skip can name the offending samples.
    """
    from datasets import Dataset as HFDataset

    hf_ds = HFDataset.from_dict({"_idx": list(range(len(streaming_ds)))})

    def _transform(example):
        idx = example["_idx"]
        if isinstance(idx, list):
            records = [streaming_ds[i] for i in idx]
            keys: set[str] = set()
            for r in records:
                keys.update(r.keys())
            out = {k: [r.get(k) for r in records] for k in keys}
            out["_record_idx"] = idx
            return out
        rec = streaming_ds[idx]
        rec["_record_idx"] = idx
        return rec

    hf_ds.set_transform(_transform)
    return hf_ds


def build_balanced_indices(
    ben_dataset,
    indices: list[int],
    balance_keys: list[str],
    power: float = 0.5,
    seed: int = 42,
) -> list[int]:
    """Resample ``indices`` (with replacement) to flatten a joint-attribute imbalance.

    Motivation: BigEarthNet.txt's captioning references are dominated by a
    fixed scaffold ("This satellite image, captured during the [season]
    season in [country], ... within the '[climate_zone]' climate zone...").
    When one (country, season, climate_zone) combination is heavily
    over-represented in the training pool (e.g. Finland+Spring), the
    loss-minimizing strategy under teacher-forced cross-entropy is to predict
    that combination's scaffold values regardless of image content — the
    per-image conditioning signal is cheap to ignore relative to the reward
    for predicting the marginal mode. This resamples the *training* index
    list (only) so every value of ``balance_keys`` (jointly) is seen roughly
    equally often per epoch, removing the "safe bet" of defaulting to the
    plurality combination.

    Parameters
    ----------
    ben_dataset : BigEarthNetTXT
        Must support ``get_attribute(key)`` returning one value per dataset
        index (see ``data_loader.py``).
    indices : list[int]
        The *training* index list to resample (e.g. after held-out validation
        indices have already been carved out). Do NOT pass validation/bench
        indices through this — the eval/bench distribution must stay natural
        so BLEU/accuracy numbers remain paper-comparable.
    balance_keys : list[str]
        One or more attribute names to form a joint stratification key, e.g.
        ``["country"]``, ``["country", "season"]``, or
        ``["country", "season", "climate_zone"]``. Order does not matter
        (keys are combined into a single tuple key).
    power : float
        Interpolates between natural sampling (``power=0.0``, returns
        ``indices`` unchanged) and full inverse-frequency balancing
        (``power=1.0``, every joint-key cell gets equal expected mass).
        ``power=0.5`` (sqrt-inverse) is a common compromise: it substantially
        upweights rare combinations without extreme repeat rates on
        near-singleton cells. Values >1.0 over-correct (rare cells become
        MORE frequent than common ones) and are not recommended.
    seed : int
        Seed for the resampling draw (independent of the train/val split
        seed, so re-running with a different ``seed`` gives a different
        resampled draw over the same underlying pool).

    Returns
    -------
    A new list of dataset indices, same length as the input ``indices``,
    drawn with replacement according to the joint-key inverse-frequency
    weights. Pass this directly as ``StreamingRecordDataset(indices=...)``.

    Notes
    -----
    - This resamples the *index list*, not a runtime ``torch.utils.data``
      ``Sampler`` — it is computed once, up front, as plain Python/NumPy, so
      it composes safely with however ``accelerate``/DDP later shards
      ``train_dataset`` across ranks (a runtime ``WeightedRandomSampler``
      would need a custom ``Trainer.get_train_dataloader`` override to avoid
      conflicting with Trainer's own per-rank sharding logic; pre-resampling
      the index list sidesteps that entirely).
    - Attribute values are read via ``get_attribute`` for the *entire*
      dataset in one pass (cheap: annotations only, no image I/O), then
      subset to ``indices``.
    - Missing/None attribute values are grouped into a single ``"<NA>"``
      cell rather than dropped, so no training samples are silently lost.
    """
    if power <= 0.0:
        return list(indices)

    attr_lists = {key: ben_dataset.get_attribute(key) for key in balance_keys}

    def _cell_key(ds_idx: int) -> tuple:
        return tuple(
            attr_lists[key][ds_idx] if attr_lists[key][ds_idx] is not None else "<NA>"
            for key in balance_keys
        )

    keys_per_index = [_cell_key(i) for i in indices]

    cell_counts: dict[tuple, int] = {}
    for k in keys_per_index:
        cell_counts[k] = cell_counts.get(k, 0) + 1

    cell_weights = {k: n ** (-power) for k, n in cell_counts.items()}
    sample_weights = np.array([cell_weights[k] for k in keys_per_index], dtype=np.float64)
    sample_weights /= sample_weights.sum()

    rng = np.random.default_rng(seed)
    resampled_positions = rng.choice(len(indices), size=len(indices), replace=True, p=sample_weights)
    resampled_indices = [indices[i] for i in resampled_positions]

    print(f"[balance] keys={balance_keys} power={power} "
          f"unique_cells={len(cell_counts)} "
          f"min_cell={min(cell_counts.values())} max_cell={max(cell_counts.values())} "
          f"(imbalance ratio {max(cell_counts.values())/min(cell_counts.values()):.1f}:1 before balancing)")

    resampled_keys = [_cell_key(i) for i in resampled_indices]
    resampled_counts: dict[tuple, int] = {}
    for k in resampled_keys:
        resampled_counts[k] = resampled_counts.get(k, 0) + 1
    print(f"[balance] after resampling: min_cell={min(resampled_counts.values())} "
          f"max_cell={max(resampled_counts.values())} "
          f"(imbalance ratio {max(resampled_counts.values())/min(resampled_counts.values()):.1f}:1)")

    top5 = sorted(cell_counts.items(), key=lambda kv: -kv[1])[:5]
    bottom5 = sorted(cell_counts.items(), key=lambda kv: kv[1])[:5]
    print(f"[balance] largest cells (before): {top5}")
    print(f"[balance] smallest cells (before): {bottom5}")

    return resampled_indices


def partition_indices(
    ds,
    rng: random.Random,
    n_clients: int,
    partition: str,
    samples: int,
    min_per_client: int,
) -> list[list[int]]:
    """Split dataset indices among federated clients.

    ``partition="random"`` shuffles globally and cuts contiguous chunks (IID).
    Otherwise whole groups (``country``/``season``/``climate_zone``) are
    assigned to clients with a greedy largest-group-first / least-loaded-client
    policy, giving strongly non-IID per-site data.  ``samples`` caps the total
    number of sampled records, distributed proportionally to group sizes.
    """
    total = len(ds)

    if partition == "random":
        indices = list(range(total))
        rng.shuffle(indices)
        per_client = samples // n_clients
        if per_client <= min_per_client:
            raise ValueError(
                f"per-client size {per_client} must be larger than min_per_client={min_per_client}. "
                "Increase --samples or lower --validation_size_per_client."
            )
        return [indices[c * per_client:(c + 1) * per_client] for c in range(n_clients)]

    attr = ds.get_attribute(partition)
    groups: dict[str, list[int]] = {}
    for idx, value in enumerate(attr):
        groups.setdefault(value if value is not None else "unknown", []).append(idx)

    loads = [0] * n_clients
    assignment: list[list[str]] = [[] for _ in range(n_clients)]
    for key, idxs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        client = min(range(n_clients), key=lambda c: loads[c])
        assignment[client].append(key)
        loads[client] += len(idxs)

    print(f"  partition={partition}, groups={len(groups)}, client load balance: {loads}")

    client_indices: list[list[int]] = []
    for c in range(n_clients):
        idxs = [i for key in assignment[c] for i in groups[key]]
        rng.shuffle(idxs)
        budget = max(round(samples * len(idxs) / total), min_per_client + 1)
        client_indices.append(idxs[:budget])
    return client_indices
