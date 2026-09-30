"""Leakage-safe validation for agent-curated training AnnData files."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ALLOWED_EXTRA_VAR = {"curation_selected"}
MIN_CELLS_PER_LABEL = 3


def _finite_matrix(matrix: Any) -> bool:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    return bool(np.isfinite(values).all())


def _equal_matrix(left: Any, right: Any, name: str) -> None:
    if left.shape != right.shape:
        raise ValueError(f"immutable matrix {name!r} shape differs: {left.shape} != {right.shape}")
    if not _finite_matrix(left) or not _finite_matrix(right):
        raise ValueError(f"matrix {name!r} must be finite")
    if sparse.issparse(left) and sparse.issparse(right):
        difference = left.tocsr(copy=True) - right.tocsr(copy=True)
        difference.eliminate_zeros()
        if difference.nnz:
            raise ValueError(f"immutable matrix {name!r} values differ")
        return
    left_values = left.toarray() if sparse.issparse(left) else np.asarray(left)
    right_values = right.toarray() if sparse.issparse(right) else np.asarray(right)
    if not np.array_equal(left_values, right_values, equal_nan=False):
        raise ValueError(f"immutable matrix {name!r} values differ")


def _equal_value(left: Any, right: Any, name: str) -> None:
    """Recursively compare AnnData ``uns`` values after HDF5 round-trips."""

    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            raise ValueError(f"immutable {name} keys differ")
        for key in left:
            _equal_value(left[key], right[key], f"{name}.{key}")
        return
    if isinstance(left, Sequence) and not isinstance(left, (str, bytes, np.ndarray)):
        if not isinstance(right, Sequence) or isinstance(right, (str, bytes, np.ndarray)):
            raise ValueError(f"immutable {name} type differs")
        if len(left) != len(right):
            raise ValueError(f"immutable {name} length differs")
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            _equal_value(left_item, right_item, f"{name}[{index}]")
        return
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        left_array, right_array = np.asarray(left), np.asarray(right)
        if left_array.shape != right_array.shape:
            raise ValueError(f"immutable {name} shape differs")
        if np.issubdtype(left_array.dtype, np.number) and np.issubdtype(
            right_array.dtype, np.number
        ):
            equal = np.array_equal(left_array, right_array, equal_nan=True)
        else:
            equal = np.array_equal(left_array, right_array)
        if not equal:
            raise ValueError(f"immutable {name} values differ")
        return
    if bool(pd.isna(left)) and bool(pd.isna(right)):
        return
    if left != right:
        raise ValueError(f"immutable {name} value differs")


def _equal_series(left: pd.Series, right: pd.Series, name: str, *, axis: str = "obs") -> None:
    """Compare values exactly while allowing category/string dtype round-trips.

    ``axis`` names the axis being compared so a ``var`` tamper is not reported as an
    "immutable obs column ... at curated row N" (wrong axis, wrong index).
    """

    left_values = left.astype(object).to_numpy()
    right_values = right.astype(object).to_numpy()
    position = "row" if axis == "obs" else "gene"
    if len(left_values) != len(right_values):
        raise ValueError(f"curated {axis} column {name!r} has the wrong length")
    both_missing = pd.isna(left_values) & pd.isna(right_values)
    equal = np.asarray(left_values == right_values, dtype=bool) | both_missing
    if not equal.all():
        first = int(np.flatnonzero(~equal)[0])
        raise ValueError(
            f"immutable {axis} column {name!r} differs at curated {position} {first}: "
            f"{left_values[first]!r} != {right_values[first]!r}"
        )


def validate_curated_train(curated: ad.AnnData, canonical: ad.AnnData) -> dict[str, Any]:
    """Prove that a curated file is a row subset of canonical training data.

    Cells may be removed and reordered.  Canonical observation values, the
    complete feature axis, and every canonical ``var`` value are immutable.
    The sole permitted feature annotation is a boolean ``curation_selected``
    mask; this makes feature selection explicit without allowing an agent to
    rewrite canonical HVGs or train-derived source statistics.
    """

    if "split" not in canonical.obs or "source_index" not in canonical.obs:
        raise ValueError("canonical dataset lacks split/source_index")
    if curated.n_obs == 0:
        raise ValueError("curated data must retain at least one training cell")
    if "source_index" not in curated.obs:
        raise ValueError("curated data must retain obs['source_index']")
    canonical_train = canonical[canonical.obs["split"].astype(str).eq("train")]
    if not canonical_train.obs["source_index"].astype(str).is_unique:
        raise ValueError("canonical training source_index is not unique")
    curated_ids = curated.obs["source_index"].astype(str)
    if not curated_ids.is_unique:
        raise ValueError("curated source_index must be unique; duplicated cells are forbidden")
    lookup = pd.Series(
        np.arange(canonical_train.n_obs),
        index=canonical_train.obs["source_index"].astype(str).to_numpy(),
    )
    missing = sorted(set(curated_ids).difference(lookup.index))
    if missing:
        raise ValueError(
            f"curated data contains {len(missing)} non-training/unknown source_index values"
        )
    expected = canonical_train[lookup.loc[curated_ids].to_numpy()]
    if "cell_type" not in curated.obs:
        raise ValueError("curated data must retain obs['cell_type']")
    canonical_counts = canonical_train.obs["cell_type"].astype(str).value_counts()
    curated_counts = curated.obs["cell_type"].astype(str).value_counts()
    insufficient = {
        label: {
            "observed": int(curated_counts.get(label, 0)),
            "required": int(min(MIN_CELLS_PER_LABEL, count)),
        }
        for label, count in canonical_counts.items()
        if int(curated_counts.get(label, 0)) < min(MIN_CELLS_PER_LABEL, int(count))
    }
    if insufficient:
        raise ValueError(f"curated per-label support is insufficient: {insufficient}")

    if not np.array_equal(curated.var_names.astype(str), canonical.var_names.astype(str)):
        raise ValueError("curated var_names must exactly equal the canonical feature axis and order")
    missing_var = sorted(set(canonical.var.columns).difference(curated.var.columns))
    extra_var = set(curated.var.columns).difference(canonical.var.columns)
    if missing_var:
        raise ValueError(f"curated data dropped canonical var columns: {missing_var}")
    if not extra_var.issubset(ALLOWED_EXTRA_VAR):
        raise ValueError(f"unsupported added var columns: {sorted(extra_var)}")
    for column in canonical.var.columns:
        _equal_series(curated.var[column], canonical.var[column], f"var.{column}", axis="var")
    if "curation_selected" in curated.var:
        values = curated.var["curation_selected"]
        if values.isna().any() or not pd.api.types.is_bool_dtype(values.dtype):
            raise ValueError("var['curation_selected'] must be a complete boolean mask")
        if not values.astype(bool).any():
            raise ValueError("var['curation_selected'] must select at least one feature")

    missing_obs = sorted(set(canonical.obs.columns).difference(curated.obs.columns))
    extra_obs = sorted(set(curated.obs.columns).difference(canonical.obs.columns))
    if missing_obs:
        raise ValueError(f"curated data dropped immutable obs columns: {missing_obs}")
    if extra_obs:
        raise ValueError(f"unsupported added obs columns: {extra_obs}")
    for column in canonical.obs.columns:
        _equal_series(curated.obs[column].reset_index(drop=True), expected.obs[column].reset_index(drop=True), column)
    if not np.array_equal(curated.obs_names.astype(str), expected.obs_names.astype(str)):
        raise ValueError("curated obs_names must match canonical rows selected by source_index")

    _equal_matrix(curated.X, expected.X, "X")
    canonical_layers = set(canonical.layers.keys())
    curated_layers = set(curated.layers.keys())
    if curated_layers != canonical_layers:
        raise ValueError(
            f"curated layers must exactly match canonical layers: "
            f"{sorted(curated_layers)} != {sorted(canonical_layers)}"
        )
    for layer in sorted(canonical_layers):
        _equal_matrix(curated.layers[layer], expected.layers[layer], f"layers[{layer!r}]")

    for slot in ("obsm", "varm", "obsp", "varp"):
        curated_slot = getattr(curated, slot)
        canonical_slot = getattr(canonical, slot)
        if set(curated_slot.keys()) != set(canonical_slot.keys()):
            raise ValueError(f"curated {slot} keys must exactly match canonical keys")
        expected_slot = getattr(expected, slot)
        for key in canonical_slot.keys():
            _equal_matrix(curated_slot[key], expected_slot[key], f"{slot}[{key!r}]")
    if (curated.raw is None) != (canonical.raw is None):
        raise ValueError("curated raw slot presence must match canonical")
    if curated.raw is not None:
        _equal_matrix(curated.raw.X, expected.raw.X, "raw.X")
    curated_uns = dict(curated.uns)
    curation_metadata = curated_uns.pop("curation", None)
    _equal_value(curated_uns, dict(canonical.uns), "uns")
    if curation_metadata is not None and not isinstance(curation_metadata, Mapping):
        raise ValueError("optional uns['curation'] must be a metadata mapping")
    return {
        "valid": True,
        "n_curated": int(curated.n_obs),
        "n_canonical_train": int(canonical_train.n_obs),
        "retained_fraction": float(curated.n_obs / max(canonical_train.n_obs, 1)),
        "has_curation_selected": "curation_selected" in curated.var,
        "minimum_cells_per_label": MIN_CELLS_PER_LABEL,
        "cells_per_label": {
            str(label): int(count) for label, count in curated_counts.items()
        },
    }
