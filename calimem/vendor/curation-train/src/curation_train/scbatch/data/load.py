"""Single, strict entry point for the three harmonized AnnData datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import anndata as ad

DATA_DIR = Path(__file__).resolve().parent
ROOT = DATA_DIR.parent

with (ROOT / "configs" / "datasets.json").open(encoding="utf-8") as handle:
    _CONFIG = json.load(handle)

DATASETS = tuple(_CONFIG["datasets"])
CURATED_ARTIFACT_RULES = dict(_CONFIG["curated_artifact"])


def _check_name(name: str) -> None:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {', '.join(DATASETS)}")


def path(name: str) -> Path:
    """Return the harmonized H5AD path for a dataset alias."""
    _check_name(name)
    return DATA_DIR / _CONFIG["datasets"][name]["harmonized_file"]


def source_path(name: str) -> Path:
    """Return the immutable downloaded source path for a dataset alias."""
    _check_name(name)
    return DATA_DIR / "source" / _CONFIG["datasets"][name]["source_file"]


def task_config(name: str) -> dict:
    """Return a defensive copy of the frozen dataset configuration."""
    _check_name(name)
    return dict(_CONFIG["datasets"][name])


def load_dataset(
    name: str,
    splits: str | Iterable[str] | None = None,
    *,
    backed: str | None = None,
) -> ad.AnnData:
    """Load a harmonized dataset and optionally subset immutable splits."""
    file_path = path(name)
    if not file_path.exists():
        raise FileNotFoundError(
            f"harmonized dataset not found: {file_path}. Run `python -m data.prepare_data {name}`."
        )
    adata = ad.read_h5ad(file_path, backed=backed)
    if splits is None:
        return adata
    wanted = [splits] if isinstance(splits, str) else list(splits)
    invalid = set(wanted) - {"train", "val", "test"}
    if invalid:
        raise ValueError(f"invalid split(s): {sorted(invalid)}")
    view = adata[adata.obs["split"].isin(wanted)]
    return view.copy() if backed is None else view
