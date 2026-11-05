"""Canonical AnnData loader."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import anndata as ad

from .configs import get_config


DATA_DIR = Path(__file__).resolve().parent


def dataset_path(name: str, data_dir: str | Path | None = None) -> Path:
    config = get_config(name)
    root = DATA_DIR if data_dir is None else Path(data_dir)
    return root / config.filename


def load_dataset(
    name: str,
    splits: str | Iterable[str] | None = None,
    *,
    backed: str | None = None,
    data_dir: str | Path | None = None,
) -> ad.AnnData:
    """Load a benchmark dataset, optionally subsetting fixed splits.

    A copy is returned after subsetting so callers cannot accidentally retain a
    view into a backed object and mutate the canonical file.
    """

    path = dataset_path(name, data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; run `python -m data.prepare --dataset {name}`"
        )
    adata = ad.read_h5ad(path, backed=backed)
    if splits is None:
        return adata
    requested = {splits} if isinstance(splits, str) else set(splits)
    invalid = requested.difference({"train", "val", "test"})
    if invalid:
        raise ValueError(f"invalid split names: {sorted(invalid)}")
    return adata[adata.obs["split"].isin(requested)].to_memory().copy()


def task_config(name: str) -> dict:
    """Return the serialized frozen task configuration."""

    config = get_config(name)
    return {
        "name": config.name,
        "task_type": config.task_type,
        "label_key": config.label_key,
        "evaluation_label_key": config.evaluation_label_key,
        "group_key": config.group_key,
        "default_model": config.default_model,
        "unknown_label": config.unknown_label,
        "rejection_threshold": config.rejection_threshold,
        "minimum_coverage": config.minimum_coverage,
        "development_metric": config.development_metric,
        "headline_metric": config.headline_metric,
        "group_split_rule": config.group_split_rule,
        "scored": config.scored,
        "role": config.role,
        "baseline_headline": dict(config.baseline_headline),
        "description": config.description,
    }
