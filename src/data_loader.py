"""
BigEarthNet.txt data loader for vision-language model fine-tuning.

Loads the text annotations (BigEarthNet.txt, from the Hugging Face Hub or a local
copy) and the matching BigEarthNet v2.0 image patches from either the raw GeoTIFF
directories or an LMDB. Falls back to synthetic mock images when no image source
is given, which keeps the pipeline testable on any machine.

Four sub-tasks (types):
  - captioning       → free-text scene description
  - binary           → yes / no VQA
  - mcq              → multiple-choice VQA
  - bounding box     → referring-expression localisation

Subset download
---------------
Set ``auto_download=True`` in ``BENConfig`` (or call ``download_ben_subset()``) to
download the **Lithuania-Summer** LMDB subset (~2.48 GB) from Hugging Face. This
subset contains all BigEarthNet v2.0 patches from Lithuania acquired during summer
months — a practical working set for experiments without downloading the full
117 GB Zenodo archive.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset as hf_load_dataset
from torch.utils.data import DataLoader, Dataset

try:
    from huggingface_hub import hf_hub_download
    _HF_HUB_AVAILABLE = True
except ImportError:
    _HF_HUB_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Pre-converted LMDB subset identifiers (Hugging Face)
HF_LITHUANIA_SUMMER_REPO = "hackelle/BigEarthNetV2-Lithuania-Summer-LMDB"
LITHUANIA_SUMMER_LMDB_FILES = {
    "data.mdb": "BENv2_lithuania_summer.lmdb/data.mdb",
    "lock.mdb": "BENv2_lithuania_summer.lmdb/lock.mdb",
    "metadata.parquet": "metadata_lithuania_summer.parquet",
}
_SUBSET_SIZE_GB = 2.48

SENTINEL2_RGB_BANDS = ("B04", "B03", "B02")       # 10 m resolution
SENTINEL2_10M_BANDS = ("B02", "B03", "B04", "B08")
SENTINEL2_20M_BANDS = ("B05", "B06", "B07", "B8A", "B11", "B12")
SENTINEL1_BANDS = ("VV", "VH")

# All 12 BigEarthNet v2.0 S2 bands (B10 is excluded upstream: cirrus-only,
# dropped from the official product). Native GSD varies by band -- 10 m for
# the 4 "10m" bands, 20 m for the rest -- see SENTINEL2_BAND_RESOLUTION_M.
SENTINEL2_ALL_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
# The 9 bands beyond the RGB triplet, in a fixed order used everywhere below.
SENTINEL2_EXTRA_BANDS = tuple(b for b in SENTINEL2_ALL_BANDS if b not in SENTINEL2_RGB_BANDS)

# RS-InternVL spec (Section 4.2): Only 10m + 20m bands (60m bands B01, B09 excluded)
# Saves 17% I/O vs loading all 12 bands then dropping 2.
SENTINEL2_RS_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
SENTINEL2_RS_EXTRA_BANDS = tuple(b for b in SENTINEL2_RS_BANDS if b not in SENTINEL2_RGB_BANDS)  # 7 bands

SENTINEL2_BAND_COMBINATIONS = {
    "rgb": SENTINEL2_RGB_BANDS,          # 3 bands: true color only
    "all": SENTINEL2_ALL_BANDS,          # 12 bands: every BigEarthNet.txt S2 band
    "rs": SENTINEL2_RS_BANDS,            # 10 bands: RS-InternVL spec (no B01, B09)
}
# Native ground sample distance per band, in meters (needed to resample every
# band onto one common pixel grid before stacking -- 60m bands (B01, B09) are
# 20x20 px, 20m bands are 60x60 px, 10m bands are 120x120 px per 120x120 patch).
SENTINEL2_BAND_RESOLUTION_M = {
    "B01": 60, "B09": 60,
    "B05": 20, "B06": 20, "B07": 20, "B8A": 20, "B11": 20, "B12": 20,
    "B02": 10, "B03": 10, "B04": 10, "B08": 10,
}

S1_MEAN = {"VV": -12.643863677978516, "VH": -19.352558135986328}
S1_STD = {"VV": 5.133493900299072, "VH": 5.590505599975586}
# Official per-band train-split statistics for all 12 S2 bands and 2 S1 bands,
# from BIFOLD-BigEarthNetv2-0/BigEarthNet.txt's ben_txt_datamodule.py.
# Computed on 120x120 nearest-neighbor-interpolated images of the official
# train split.
S2_MEAN = {
    "B01": 361.0767822265625,
    "B02": 438.3720703125,
    "B03": 614.0556640625,
    "B04": 588.4096069335938,
    "B05": 942.8433227539062,
    "B06": 1769.931640625,
    "B07": 2049.551513671875,
    "B08": 2193.2919921875,
    "B8A": 2235.556640625,
    "B09": 2241.455322265625,
    "B11": 1568.226806640625,
    "B12": 997.7324829101562,
}
S2_STD = {
    "B01": 575.0687255859375,
    "B02": 607.02685546875,
    "B03": 603.2968139648438,
    "B04": 684.56884765625,
    "B05": 738.4326782226562,
    "B06": 1100.4560546875,
    "B07": 1275.805419921875,
    "B08": 1369.3717041015625,
    "B8A": 1356.5440673828125,
    "B09": 1316.393310546875,
    "B11": 1070.1612548828125,
    "B12": 813.5276489257812,
}

# ---------------------------------------------------------------------------
# Subset download
# ---------------------------------------------------------------------------


def download_ben_subset(
    target_dir: str | Path | None = None,
    repo_id: str = HF_LITHUANIA_SUMMER_REPO,
    quiet: bool = False,
) -> str:
    """Download the Lithuania-Summer LMDB subset (~2.48 GB) from Hugging Face.

    The download includes both the LMDB image database (Sentinel-1 + Sentinel-2)
    and the matching metadata parquet.  Files are cached by ``huggingface_hub``;
    subsequent calls with the same ``target_dir`` are no-ops.

    Parameters
    ----------
    target_dir :
        Destination directory. If ``None``, uses ``~/.cache/bigearthnet-lmdb/``.
    repo_id :
        Hugging Face dataset repository (default: Lithuania-Summer).
    quiet :
        Suppress progress output.

    Returns
    -------
    str
        Absolute path to the downloaded ``.lmdb`` directory, suitable for
        passing as ``lmdb_file`` to ``BENConfig`` or ``create_ben_dataset()``.
    """
    if not _HF_HUB_AVAILABLE:
        raise ImportError(
            "huggingface_hub is required for auto-download. "
            "Install it with: pip install huggingface_hub"
        )

    target = Path(target_dir or Path.home() / ".cache" / "bigearthnet-lmdb")
    target.mkdir(parents=True, exist_ok=True)

    lmdb_dir = target / "BENv2_lithuania_summer.lmdb"
    lmdb_dir.mkdir(exist_ok=True)

    for local_name, remote_path in LITHUANIA_SUMMER_LMDB_FILES.items():
        hf_hub_download(
            repo_id=repo_id,
            filename=remote_path,
            repo_type="dataset",
            local_dir=str(target),
        )

    if not quiet:
        print(f"BEN subset LMDB ready at: {lmdb_dir}")
        print(f"  metadata: {target / 'metadata_lithuania_summer.parquet'}")

    return str(lmdb_dir)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class BENConfig:
    """Configuration for the BigEarthNet.txt data loader."""

    # Hugging Face dataset identifier
    hf_path: str = "BIFOLD-BigEarthNetv2-0/BigEarthNet.txt"

    # BigEarthNet v2.0 image directories (leave None to use mock images)
    s1_dir: str | None = None
    s2_dir: str | None = None

    # Pre-converted LMDB directory (alternative to s1_dir / s2_dir)
    lmdb_file: str | None = None

    # Auto-download the Lithuania-Summer LMDB subset if `lmdb_file` is not set
    # or the target path does not exist yet (~2.48 GB download)
    auto_download: bool = False

    # Image spatial size (native BigEarthNet patches are 120 × 120)
    img_size: int = 120

    # Which S2 bands to load: "rs" (10 bands, RS-InternVL), "all" (12 bands)
    # or "rgb" (3 bands). See SENTINEL2_BAND_COMBINATIONS.
    s2_bands: str = "all"

    # Task types to include (None = all)
    types: list[str] | None = None

    # Categories to filter (None = all)
    categories: list[str] | None = None

    # Countries to include (None = all). Uses the "country" column of the
    # BigEarthNet.txt annotations, e.g. ["Lithuania", "Finland"].
    countries: list[str] | None = None

    # Generic annotation attribute filter (supersedes `countries` when both are
    # set). Keeps only rows where annotations[filter_column] is in filter_values,
    # e.g. filter_column="season", filter_values=["Summer"].
    filter_column: str | None = None
    filter_values: list[str] | None = None

    # LMDB metadata parquet filename (None = auto-detect). The Lithuania-Summer
    # subset uses "metadata_lithuania_summer.parquet"; the full dataset
    # (hackelle/BigEarthNetV2-LMDB) uses "metadata.parquet".
    lmdb_metadata_name: str | None = None

    # Splits to load
    splits: list[str] | None = None

    # Debug subset size (0 = full dataset)
    debug_size: int = 500

    # Number of workers for image loading
    num_workers: int = 0

    # Random seed for reproducibility
    seed: int = 42


# ---------------------------------------------------------------------------
# Mock image provider (when no local BigEarthNet data is available)
# ---------------------------------------------------------------------------


class _MockImageProvider:
    """Generates synthetic multi-spectral images for debug / testing."""

    def __init__(self, img_size: int = 120, seed: int = 42, s2_bands: str = "all"):
        self.img_size = img_size
        self._rng = random.Random(seed)
        self.s2_bands = s2_bands

    def __call__(self, patch_id: str, s1_name: str) -> dict[str, torch.Tensor]:
        s2_rgb = torch.zeros(3, self.img_size, self.img_size)
        for c in range(3):
            s2_rgb[c] = torch.rand(self.img_size, self.img_size) * 0.5 + 0.1
        s1 = torch.zeros(2, self.img_size, self.img_size)
        for c in range(2):
            s1[c] = torch.rand(self.img_size, self.img_size) * 0.3 + 0.05
        s2_extra = None
        extra_bands = {"all": SENTINEL2_EXTRA_BANDS, "rs": SENTINEL2_RS_EXTRA_BANDS}.get(self.s2_bands)
        if extra_bands:
            s2_extra = torch.rand(len(extra_bands), self.img_size, self.img_size) * 0.5 + 0.1
        return {"s2_rgb": s2_rgb, "s1": s1, "s2_extra": s2_extra}


# ---------------------------------------------------------------------------
# BigEarthNet directory image provider
# ---------------------------------------------------------------------------


_S2_SCENE_RE = re.compile(r"^(S2[A-Z]_MSIL2A_\d{8}T\d{6}_N\d{4}_R\d{3}_T\d{2}[A-Z]{3})_\d+_\d+$")
_S1_SCENE_RE = re.compile(r"^(S1[A-Z]_IW_GRDH_1SDV_\d{8}T\d{6})_[A-Z0-9]+_\d+_\d+$")


def _scene_dir(root: Path, name: str) -> Path:
    """Scene-nested mirrors store <scene>/<patch>/<bands>, where scene = patch id
    minus its trailing coordinate suffix (row/col, plus the UTM zone for S1)."""
    for pattern in (_S2_SCENE_RE, _S1_SCENE_RE):
        m = pattern.match(name)
        if m:
            return root / m.group(1)
    return root / name


def _patch_dir(root: Path, name: str) -> Path:
    """Resolve a patch's directory under either layout the mirrors use:

    * scene-nested: <root>/<scene>/<name>
    * flat (official Zenodo tar): <root>/<name>
    """
    nested = _scene_dir(root, name) / name
    if nested.exists():
        return nested
    return root / name


class _BigEarthNetImageProvider:
    """Loads actual GeoTIFF patches from the BigEarthNet v2.0 directory tree.

    Expected directory structure::

        <s2_dir>/
            S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57/
                S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57_B02.tif
                S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57_B03.tif
                ...

        <s1_dir>/
            S1B_IW_GRDH_1SDV_20170612T165809_33UUP_26_57/
                S1B_IW_GRDH_1SDV_20170612T165809_33UUP_26_57_VV.tif
                ...
    """

    def __init__(self, s1_dir: str, s2_dir: str, img_size: int = 120, s2_bands: str = "all"):
        self.s1_root = Path(s1_dir)
        self.s2_root = Path(s2_dir)
        self.img_size = img_size
        self.s2_bands = s2_bands

    def _read_s2_band(self, rasterio_mod, s2_patch: Path, patch_id: str, band: str) -> np.ndarray:
        """Read one S2 band and resample it (nearest, matching the official
        BigEarthNet.txt loader's default) onto the 120x120 10m-resolution grid.

        BigEarthNet bands are natively 10 m (120x120 px), 20 m (60x60 px), or
        60 m (20x20 px) -- all covering the same ~1.2 km patch footprint, so
        every band must be resampled to a common pixel grid before stacking.
        """
        import torch.nn.functional as F

        path = s2_patch / f"{patch_id}_{band}.tif"
        with rasterio_mod.open(path) as src:
            arr = src.read(1).astype(np.float32)
        if arr.shape != (120, 120):
            t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
            t = F.interpolate(t, size=(120, 120), mode="nearest")
            arr = t.squeeze(0).squeeze(0).numpy()
        return np.clip((arr - S2_MEAN[band]) / S2_STD[band], -2.0, 2.0)

    def __call__(self, patch_id: str, s1_name: str) -> dict[str, torch.Tensor]:
        import rasterio
        import torch.nn.functional as F

        s2_patch = _patch_dir(self.s2_root, patch_id)
        s1_patch = _patch_dir(self.s1_root, s1_name)

        # RGB composite from 10 m bands
        rgb = [self._read_s2_band(rasterio, s2_patch, patch_id, band) for band in SENTINEL2_RGB_BANDS]
        s2_rgb = torch.from_numpy(np.stack(rgb, axis=0))

        # Remaining S2 bands (only read when requested -- extra I/O otherwise unused).
        # "all" = 9 extra bands (B01,B05,B06,B07,B08,B8A,B09,B11,B12) — includes 60m B01,B09
        # "rs" = 7 extra bands (B05,B06,B07,B08,B8A,B11,B12) — RS-InternVL spec, no 60m bands
        s2_extra = None
        if self.s2_bands == "all":
            extra = [self._read_s2_band(rasterio, s2_patch, patch_id, band) for band in SENTINEL2_EXTRA_BANDS]
            s2_extra = torch.from_numpy(np.stack(extra, axis=0))
        elif self.s2_bands == "rs":
            extra = [self._read_s2_band(rasterio, s2_patch, patch_id, band) for band in SENTINEL2_RS_EXTRA_BANDS]
            s2_extra = torch.from_numpy(np.stack(extra, axis=0))

        # SAR from two bands
        sar = []
        for band in SENTINEL1_BANDS:
            path = s1_patch / f"{s1_name}_{band}.tif"
            with rasterio.open(path) as src:
                arr = src.read(1).astype(np.float32)
            arr = np.clip((arr - S1_MEAN[band]) / S1_STD[band], -2.0, 2.0)
            sar.append(arr)
        s1 = torch.from_numpy(np.stack(sar, axis=0))

        if self.img_size != 120:
            size = [self.img_size, self.img_size]
            s2_rgb = F.interpolate(s2_rgb.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
            s1 = F.interpolate(s1.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
            if s2_extra is not None:
                s2_extra = F.interpolate(s2_extra.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)

        return {"s2_rgb": s2_rgb, "s1": s1, "s2_extra": s2_extra}


# ---------------------------------------------------------------------------
# Main Dataset class
# ---------------------------------------------------------------------------


class BigEarthNetTXT(Dataset):
    """PyTorch Dataset for BigEarthNet.txt.

    Usage modes:
      1. **debug** (default) – synthetic images, no local download needed.
      2. **full** – requires the BigEarthNet v2.0 image data on disk.

    Parameters
    ----------
    config : BENConfig
        Configuration object.
    """

    def __init__(self, config: BENConfig | None = None):
        self.config = config or BENConfig()
        self._rng = random.Random(self.config.seed)

        # ---- auto-download LMDB subset ----
        self._auto_download_lmdb()

        # ---- image provider ----
        if self.config.s2_bands not in SENTINEL2_BAND_COMBINATIONS:
            raise ValueError(
                f"s2_bands must be one of {list(SENTINEL2_BAND_COMBINATIONS)}, got {self.config.s2_bands!r}."
            )
        if self.config.lmdb_file:
            self._image_provider = self._build_lmdb_provider()
        elif self.config.s1_dir and self.config.s2_dir:
            self._image_provider = _BigEarthNetImageProvider(
                self.config.s1_dir, self.config.s2_dir, self.config.img_size, self.config.s2_bands,
            )
        else:
            self._image_provider = _MockImageProvider(
                self.config.img_size, self.config.seed, self.config.s2_bands,
            )

        self._use_mock = isinstance(self._image_provider, _MockImageProvider)

        # ---- load annotations ----
        self._annotations = self._load_annotations()

        # ---- debug subset ----
        if self.config.debug_size and self.config.debug_size < len(self._annotations):
            self._rng.shuffle(self._annotations)
            self._annotations = self._annotations[: self.config.debug_size]

        print(
            f"BEN dataset: {len(self._annotations)} samples "
            f"(types={self._group_counts('type')}, "
            f"splits={self._group_counts('split')}, "
            f"images={'mock' if self._use_mock else 'real'})"
        )

    # ------------------------------------------------------------------
    # Auto-download
    # ------------------------------------------------------------------

    def _auto_download_lmdb(self):
        """Download the Lithuania-Summer LMDB if ``auto_download`` is set."""
        if not self.config.auto_download:
            return

        if self.config.lmdb_file is None:
            self.config.lmdb_file = download_ben_subset(quiet=True)
            return

        lmdb_path = Path(self.config.lmdb_file)
        data_file = lmdb_path / "data.mdb"
        if not data_file.exists() or data_file.stat().st_size < 1_000_000:
            print(f"LMDB not found or incomplete at {self.config.lmdb_file}, downloading...")
            self.config.lmdb_file = download_ben_subset(quiet=True)

    # ------------------------------------------------------------------
    # Annotation loading
    # ------------------------------------------------------------------

    def _load_annotations(self) -> list[dict[str, Any]]:
        valid_patch_ids = self._lmdb_patch_ids()
        using_real_images = valid_patch_ids is not None

        print("  Scanning BigEarthNet.txt annotations" + (" (filtering to LMDB subset)..." if using_real_images else "..."))

        # A local directory holding BigEarthNet.txt.parquet, or a Hugging Face dataset id.
        hf_path_obj = Path(self.config.hf_path)
        if hf_path_obj.is_dir():
            # Local directory: load parquet file directly
            parquet_file = hf_path_obj / "BigEarthNet.txt.parquet"
            if parquet_file.exists():
                import pandas as pd
                print(f"  Loading annotations from {parquet_file}")
                df = pd.read_parquet(parquet_file)
                ds = df.to_dict("records")
            else:
                raise FileNotFoundError(f"Could not find BigEarthNet.txt.parquet in {self.config.hf_path}")
        else:
            # HF dataset path (string)
            dd = hf_load_dataset(self.config.hf_path, streaming=True)
            # The hub repo names its single split "all_data"; a local snapshot of the
            # same files (via --hf_path) resolves it as "train" because it ships no
            # dataset_info.json. Pick whichever split actually exists.
            split = "all_data" if "all_data" in dd else next(iter(dd))
            ds = dd[split]

        records: list[dict[str, Any]] = []
        it = iter(ds)
        try:
            for ex in it:
                if self.config.types and ex["type"] not in self.config.types:
                    continue
                if self.config.categories and ex["category"] not in self.config.categories:
                    continue
                if self.config.splits and ex["split"] not in self.config.splits:
                    continue
                if self.config.countries and ex["country"] not in self.config.countries:
                    continue
                if (
                    self.config.filter_column
                    and self.config.filter_values is not None
                    and ex.get(self.config.filter_column) not in self.config.filter_values
                ):
                    continue
                if using_real_images and ex["patch_id"] not in valid_patch_ids:
                    continue
                records.append(ex)
                if self.config.debug_size and len(records) >= self.config.debug_size:
                    break
        finally:
            # The streaming dataset spawns non-daemon prefetch threads; close the
            # generator so the process can exit instead of hanging at interpreter
            # shutdown after an early break.
            try:
                it.close()
            except Exception:
                pass

        return records

    def _lmdb_patch_ids(self) -> set[str] | None:
        """Return the set of patch IDs available in the LMDB, or ``None`` when
        using mock images (no filtering needed)."""
        if not self.config.lmdb_file:
            return None
        import pandas as pd
        meta_dir = Path(self.config.lmdb_file).parent
        meta_path = meta_dir / (self.config.lmdb_metadata_name or self._detect_metadata_name(meta_dir))
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Expected LMDB metadata at {meta_path}. "
                "Download it with ``download_ben_subset()`` or "
                "set ``auto_download=True``."
            )
        meta = pd.read_parquet(meta_path)
        return set(meta["patch_id"].tolist())

    @staticmethod
    def _detect_metadata_name(meta_dir: Path) -> str:
        """Pick the metadata parquet name for an LMDB directory.

        The full-dataset mirror (hackelle/BigEarthNetV2-LMDB) stores
        ``metadata.parquet`` next to ``BENv2.lmdb/``; the Lithuania-Summer
        subset uses ``metadata_lithuania_summer.parquet``.
        """
        candidates = ("metadata.parquet", "metadata_lithuania_summer.parquet")
        for name in candidates:
            if (meta_dir / name).exists():
                return name
        raise FileNotFoundError(
            f"No LMDB metadata parquet found in {meta_dir} "
            f"(looked for {', '.join(candidates)})."
        )

    def _group_counts(self, key: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ann in self._annotations:
            k = ann.get(key, "unknown")
            counts[k] = counts.get(k, 0) + 1
        return counts

    # ------------------------------------------------------------------
    # LMDB image provider
    # ------------------------------------------------------------------

    def _build_lmdb_provider(self):
        try:
            import lmdb
            import safetensors.torch
        except ImportError:
            raise ImportError("pip install lmdb safetensors to use LMDB mode")

        class _LMDBProvider:
            def __init__(self, lmdb_file: str, img_size: int, s2_bands: str):
                self._env = lmdb.open(lmdb_file, readonly=True, lock=False)
                self.img_size = img_size
                self.s2_bands = s2_bands

            def _band_to_120(self, t: torch.Tensor) -> torch.Tensor:
                """Resample one band tensor (native GSD, e.g. 20x20 or 60x60)
                onto the common 120x120 10m grid, matching the official
                BigEarthNet.txt loader's nearest-neighbor upsampling."""
                if tuple(t.shape[-2:]) == (120, 120):
                    return t.float()
                import torch.nn.functional as F
                return F.interpolate(
                    t.float().unsqueeze(0).unsqueeze(0), size=(120, 120), mode="nearest",
                ).squeeze(0).squeeze(0)

            def __call__(self, patch_id: str, s1_name: str) -> dict[str, torch.Tensor]:
                with self._env.begin() as txn:
                    s2_bytes = txn.get(patch_id.encode())
                    s1_bytes = txn.get(s1_name.encode())

                if s2_bytes is None or s1_bytes is None:
                    raise FileNotFoundError(f"Missing LMDB entries for {patch_id} / {s1_name}")

                s2_dict = safetensors.torch.load(s2_bytes)
                s1_dict = safetensors.torch.load(s1_bytes)

                rgb = [self._band_to_120(s2_dict[b]) for b in SENTINEL2_RGB_BANDS]
                s2_rgb = torch.stack([self._norm_s2(b, t) for b, t in zip(SENTINEL2_RGB_BANDS, rgb)])
                sar = [s1_dict[b] for b in SENTINEL1_BANDS]
                s1 = torch.stack([self._norm_s1(b, t) for b, t in zip(SENTINEL1_BANDS, sar)])

                s2_extra = None
                if self.s2_bands == "all":
                    extra = [self._band_to_120(s2_dict[b]) for b in SENTINEL2_EXTRA_BANDS]
                    s2_extra = torch.stack([self._norm_s2(b, t) for b, t in zip(SENTINEL2_EXTRA_BANDS, extra)])
                elif self.s2_bands == "rs":
                    extra = [self._band_to_120(s2_dict[b]) for b in SENTINEL2_RS_EXTRA_BANDS]
                    s2_extra = torch.stack([self._norm_s2(b, t) for b, t in zip(SENTINEL2_RS_EXTRA_BANDS, extra)])

                import torch.nn.functional as F
                if self.img_size != 120:
                    size = [self.img_size, self.img_size]
                    s2_rgb = F.interpolate(s2_rgb.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
                    s1 = F.interpolate(s1.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
                    if s2_extra is not None:
                        s2_extra = F.interpolate(s2_extra.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)

                return {"s2_rgb": s2_rgb, "s1": s1, "s2_extra": s2_extra}

            @staticmethod
            def _norm_s2(band: str, t: torch.Tensor) -> torch.Tensor:
                return torch.clamp((t.float() - S2_MEAN[band]) / S2_STD[band], -2.0, 2.0)

            @staticmethod
            def _norm_s1(band: str, t: torch.Tensor) -> torch.Tensor:
                return torch.clamp((t.float() - S1_MEAN[band]) / S1_STD[band], -2.0, 2.0)

        return _LMDBProvider(self.config.lmdb_file, self.config.img_size, self.config.s2_bands)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._annotations)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ann = self._annotations[idx]
        patch_id = ann["patch_id"]
        s1_name = ann["s1_name"]

        images = self._image_provider(patch_id, s1_name)

        return {
            "id": ann["ID"],
            "type": ann["type"],
            "category": ann.get("category"),
            "split": ann["split"],
            "country": ann.get("country"),
            "season": ann.get("season"),
            "climate_zone": ann.get("climate_zone"),
            "s2_rgb": images["s2_rgb"],
            "s1": images["s1"],
            "s2_extra": images.get("s2_extra"),
            "prompt": ann["input"],
            "response": ann["output"],
        }

    def get_attribute(self, key: str) -> list[Any]:
        """Return one annotation attribute per sample, in index order.

        Useful for non-IID partitioning (e.g. ``country``, ``season``,
        ``climate_zone``) without loading any images.
        """
        return [ann.get(key) for ann in self._annotations]

    def get_dataloader(self, **kw) -> DataLoader:
        """Create a DataLoader from this dataset."""
        defaults = dict(batch_size=1, shuffle=False, num_workers=self.config.num_workers)
        defaults.update(kw)
        return DataLoader(self, **defaults)


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def create_ben_dataset(
    types: list[str] | None = None,
    splits: list[str] | None = None,
    categories: list[str] | None = None,
    countries: list[str] | None = None,
    lmdb_metadata_name: str | None = None,
    debug_size: int = 500,
    img_size: int = 120,
    s1_dir: str | None = None,
    s2_dir: str | None = None,
    lmdb_file: str | None = None,
    auto_download: bool = False,
    seed: int = 42,
    hf_path: str | None = None,
    filter_column: str | None = None,
    filter_values: list[str] | None = None,
    s2_bands: str = "all",
) -> BigEarthNetTXT:
    """Create a BigEarthNet.txt dataset with a simpler interface.

    Set ``auto_download=True`` to download and use the Lithuania-Summer
    LMDB subset (~2.48 GB) from Hugging Face.  Pass ``lmdb_file`` to point at
    any LMDB (e.g. the full ``hackelle/BigEarthNetV2-LMDB`` mirror on an HPC
    shared filesystem) and ``countries`` to restrict the country coverage.

    ``hf_path`` overrides the annotation source (default: the HF dataset
    ``BIFOLD-BigEarthNetv2-0/BigEarthNet.txt``); pass a local Hugging Face
    dataset directory to read annotations from disk (e.g. on compute nodes
    without outbound internet).  ``filter_column``/``filter_values`` provide a
    generic attribute filter (e.g. ``season``/``["Summer"]``) that supersedes
    the ``countries`` filter when set.

    ``s2_bands`` selects which Sentinel-2 bands are loaded: ``"rs"`` (10 bands,
    RS-InternVL), ``"all"`` (12 bands) or ``"rgb"`` (3 bands). See
    ``SENTINEL2_BAND_COMBINATIONS``.
    """
    cfg = BENConfig(
        types=types,
        splits=splits,
        categories=categories,
        countries=countries,
        filter_column=filter_column,
        filter_values=filter_values,
        lmdb_metadata_name=lmdb_metadata_name,
        debug_size=debug_size,
        img_size=img_size,
        s1_dir=s1_dir,
        s2_dir=s2_dir,
        lmdb_file=lmdb_file,
        auto_download=auto_download,
        seed=seed,
        s2_bands=s2_bands,
    )
    if hf_path is not None:
        cfg.hf_path = hf_path
    return BigEarthNetTXT(cfg)

