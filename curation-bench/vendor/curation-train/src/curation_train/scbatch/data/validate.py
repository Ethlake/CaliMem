"""Validate canonical datasets and training-only curated artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype
from scipy import sparse

from .load import CURATED_ARTIFACT_RULES, DATASETS, load_dataset, task_config

REQUIRED_OBS = {"dataset", "batch", "cell_type", "split", "source_cell_id"}
REQUIRED_VAR = {"source_gene_id", "highly_variable", "hvg_score"}


def _finite(matrix) -> bool:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    return bool(np.isfinite(values).all())


def _plain(value):
    """Render an `uns` value as something JSON-comparable, for exact provenance equality."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(item) for item in np.asarray(value).tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _equal_matrix(left, right, *, atol: float = 1e-7) -> bool:
    if left.shape != right.shape:
        return False
    if sparse.issparse(left) or sparse.issparse(right):
        a = sparse.csr_matrix(left)
        b = sparse.csr_matrix(right)
        delta = a - b
        return delta.nnz == 0 or bool(np.max(np.abs(delta.data), initial=0.0) <= atol)
    return bool(np.allclose(np.asarray(left), np.asarray(right), rtol=0.0, atol=atol, equal_nan=False))


def _equal_series(left: pd.Series, right: pd.Series) -> bool:
    """Compare metadata values exactly while tolerating storage-only dtype/category changes."""
    try:
        pd.testing.assert_series_equal(
            left.reset_index(drop=True),
            right.reset_index(drop=True),
            check_dtype=False,
            check_names=False,
            check_categorical=False,
            check_exact=True,
        )
    except AssertionError:
        return False
    return True


def validate_standard(adata: ad.AnnData, name: str, *, deep: bool = False) -> dict:
    cfg = task_config(name)
    errors: list[str] = []
    if adata.shape != tuple(cfg["expected_shape"]):
        errors.append(f"shape {adata.shape} != expected {tuple(cfg['expected_shape'])}")
    missing_obs = REQUIRED_OBS - set(adata.obs)
    missing_var = REQUIRED_VAR - set(adata.var)
    if missing_obs:
        errors.append(f"missing obs columns: {sorted(missing_obs)}")
    if missing_var:
        errors.append(f"missing var columns: {sorted(missing_var)}")
    if "counts" not in adata.layers:
        errors.append("missing layers['counts']")
    if not adata.obs_names.is_unique:
        errors.append("obs_names are not unique")
    if not adata.var_names.is_unique:
        errors.append("var_names are not unique")
    if "split" in adata.obs and set(adata.obs["split"].astype(str)) - {"train", "val", "test"}:
        errors.append("split contains values outside train/val/test")
    if "dataset" in adata.obs and set(adata.obs["dataset"].astype(str)) != {name}:
        errors.append("obs['dataset'] does not match dataset alias")
    if "batch" in adata.obs and adata.obs["batch"].nunique() != cfg["expected_batches"]:
        errors.append("unexpected batch count")
    if "cell_type" in adata.obs and adata.obs["cell_type"].nunique() != cfg["expected_labels"]:
        errors.append("unexpected cell-type count")
    # The split is the benchmark's contamination boundary, so it is checked against the
    # provenance recorded INSIDE the file rather than merely for well-formedness. A
    # reshuffled split, or cells moved between splits, previously passed every check.
    observed = {
        str(key): int(value)
        for key, value in adata.obs["split"].astype(str).value_counts().items()
    }
    recorded = adata.uns.get("schema", {}).get("split_counts")
    if recorded is not None:
        expected = {str(key): int(value) for key, value in dict(recorded).items()}
        if observed != expected:
            errors.append(f"split counts {observed} != recorded provenance {expected}")
    coverage_floor = int(adata.uns.get("schema", {}).get("min_cells_for_split_coverage", 3))
    for label, group in adata.obs.groupby(adata.obs["cell_type"].astype(str), observed=True):
        if len(group) >= coverage_floor:
            present = set(group["split"].astype(str))
            if not {"train", "val", "test"}.issubset(present):
                errors.append(
                    f"cell type {label!r} has {len(group)} cells but is missing from "
                    f"{sorted({'train', 'val', 'test'} - present)}; a type that cannot appear "
                    f"in the scored cohort must not be advertised as part of the label space"
                )
    if deep:
        if not _finite(adata.X):
            errors.append("X contains nonfinite values")
        if "counts" in adata.layers and not _finite(adata.layers["counts"]):
            errors.append("counts contains nonfinite values")
        recorded_split_hash = adata.uns.get("schema", {}).get("split_sha256")
        if recorded_split_hash:
            digest = hashlib.sha256()
            for cell_id, value in zip(adata.obs_names, adata.obs["split"].astype(str)):
                digest.update(f"{cell_id}={value}\n".encode("utf-8"))
            if digest.hexdigest() != str(recorded_split_hash):
                errors.append("split assignment does not match the hash recorded at build time")
    if errors:
        raise ValueError(f"invalid canonical {name}: " + "; ".join(errors))
    return {
        "dataset": name,
        "shape": list(adata.shape),
        "splits": adata.obs["split"].value_counts().to_dict(),
        "n_batches": int(adata.obs["batch"].nunique()),
        "n_cell_types": int(adata.obs["cell_type"].nunique()),
        "n_hvg": int(adata.var["highly_variable"].sum()),
    }


def validate_curated(canonical: ad.AnnData, curated: ad.AnnData, name: str) -> dict:
    """Enforce train-only selection with an unchanged matrix and gene universe.

    This is a WHITELIST: anything the curated-artifact contract does not name is rejected,
    not ignored. A blacklist that silently accepted injected `obsm`, an overwritten
    `uns['schema']` or extra layers would leave an agent unable to tell what is actually
    part of the contract.
    """
    errors: list[str] = []
    train = canonical[canonical.obs["split"].astype(str) == "train"]
    if curated.n_obs == 0:
        errors.append("curated artifact has no cells")
    # --- strict slot whitelist ---------------------------------------------------------
    if set(curated.layers.keys()) != set(canonical.layers.keys()):
        errors.append(
            f"curated layers must exactly match canonical layers: "
            f"{sorted(curated.layers)} != {sorted(canonical.layers)}"
        )
    if len(curated.obsm):
        errors.append(f"curated artifact must not carry obsm: {sorted(curated.obsm)}")
    if len(curated.varm) or len(curated.obsp) or len(curated.varp):
        errors.append("curated artifact must not carry varm/obsp/varp")
    unexpected_uns = set(curated.uns).difference(set(canonical.uns)).difference({"curation"})
    if unexpected_uns:
        errors.append(f"unexpected uns keys (only 'curation' may be added): {sorted(unexpected_uns)}")
    for key in sorted(set(canonical.uns) & set(curated.uns)):
        if json.dumps(_plain(curated.uns[key]), sort_keys=True) != json.dumps(
            _plain(canonical.uns[key]), sort_keys=True
        ):
            errors.append(f"uns[{key!r}] differs from immutable canonical provenance")
    if not curated.obs_names.is_unique:
        errors.append("curated obs_names are not unique")
    if not curated.var_names.equals(canonical.var_names):
        errors.append("gene names/order differ from canonical data")
    canonical_var_columns = set(canonical.var.columns)
    curated_var_columns = set(curated.var.columns)
    missing_var_columns = canonical_var_columns - curated_var_columns
    unexpected_var_columns = curated_var_columns - canonical_var_columns - {"curation_selected"}
    if missing_var_columns:
        errors.append(f"missing immutable var columns: {sorted(missing_var_columns)}")
    if unexpected_var_columns:
        errors.append(f"unexpected mutable var columns: {sorted(unexpected_var_columns)}")
    for column in sorted(canonical_var_columns & curated_var_columns):
        if not curated.var[column].equals(canonical.var[column]):
            errors.append(f"var[{column!r}] differs from immutable canonical metadata")
    unknown = curated.obs_names.difference(train.obs_names)
    if len(unknown):
        errors.append(f"contains {len(unknown)} non-training/unknown cell IDs")
    if "split" in curated.obs and set(curated.obs["split"].astype(str)) != {"train"}:
        errors.append("curated obs['split'] must contain only 'train'")
    immutable_obs = tuple(canonical.obs.columns)
    for column in immutable_obs:
        if column not in curated.obs:
            errors.append(f"curated artifact lacks immutable obs[{column!r}]")
    for grouping, rule_key in (
        ("batch", "min_cells_per_batch"),
        ("cell_type", "min_cells_per_cell_type"),
    ):
        if grouping in curated.obs:
            canonical_counts = train.obs[grouping].astype(str).value_counts()
            counts = curated.obs[grouping].astype(str).value_counts()
            minimum = int(CURATED_ARTIFACT_RULES[rule_key])
            # A canonical group smaller than the floor can only be required in full;
            # demanding 10 cells from a 7-cell group is unsatisfiable, not strict.
            under_supported = sorted(
                str(value)
                for value, available in canonical_counts.items()
                if int(counts.get(value, 0)) < min(minimum, int(available))
            )
            if under_supported:
                errors.append(
                    f"curation must retain at least {minimum} cells from every training {grouping} "
                    f"(or all of them, when the canonical group is smaller); "
                    f"under-supported={under_supported}"
                )
    retention = curated.n_obs / max(len(train), 1)
    minimum_fraction = float(CURATED_ARTIFACT_RULES["min_train_fraction"])
    if retention < minimum_fraction:
        errors.append(
            f"curation retained {retention:.2%} of canonical training cells; the floor is "
            f"{minimum_fraction:.0%}. The frozen correctors estimate their parameters from "
            f"these cells -- an artifact this small is a degenerate submission, not a curation"
        )
    if "counts" not in curated.layers:
        errors.append("curated artifact lacks authoritative layers['counts']")
    if "curation_selected" in curated.var:
        selected = curated.var["curation_selected"]
        floor = int(CURATED_ARTIFACT_RULES["min_selected_features"])
        ceiling = int(CURATED_ARTIFACT_RULES["max_selected_features"])
        if not is_bool_dtype(selected.dtype):
            errors.append("var['curation_selected'] must have boolean dtype")
        elif selected.isna().any():
            errors.append("var['curation_selected'] must be a complete boolean mask")
        elif not floor <= int(selected.sum()) <= ceiling:
            # The ceiling is the canonical HVG panel size. A wider mask changes the frozen
            # recipe's feature count, so the run is no longer comparable with the
            # uncurated baseline it is being scored against.
            errors.append(
                f"var['curation_selected'] selects {int(selected.sum())} genes; the frozen "
                f"feature budget is {floor}-{ceiling}"
            )
    if errors:
        raise ValueError("invalid curated artifact: " + "; ".join(errors))

    reference = train[curated.obs_names]
    for column in immutable_obs:
        if column in curated.obs and not _equal_series(curated.obs[column], reference.obs[column]):
            errors.append(f"obs[{column!r}] differs from immutable canonical metadata")
    if not _equal_matrix(curated.X, reference.X):
        errors.append("X values differ from immutable canonical training values")
    if not _equal_matrix(curated.layers["counts"], reference.layers["counts"]):
        errors.append("layers['counts'] differs from immutable canonical training values")
    if not _finite(curated.X) or not _finite(curated.layers["counts"]):
        errors.append("curated expression contains nonfinite values")
    if errors:
        raise ValueError("invalid curated artifact: " + "; ".join(errors))
    return {
        "dataset": name,
        "n_cells": int(curated.n_obs),
        "n_genes": int(curated.n_vars),
        "n_batches": int(curated.obs["batch"].nunique()),
        "n_cell_types": int(curated.obs["cell_type"].nunique()),
        "train_retention": float(curated.n_obs / max(len(train), 1)),
        "retained_per_batch": {
            str(key): int(value)
            for key, value in curated.obs["batch"].astype(str).value_counts().items()
        },
        "retained_per_cell_type": {
            str(key): int(value)
            for key, value in curated.obs["cell_type"].astype(str).value_counts().items()
        },
        "rules": {key: value for key, value in CURATED_ARTIFACT_RULES.items()
                  if not key.startswith("_")},
        "has_curation_selected": bool("curation_selected" in curated.var),
        "n_selected_genes": int(
            curated.var["curation_selected"].astype(bool).sum()
            if "curation_selected" in curated.var
            else curated.var["highly_variable"].astype(bool).sum()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help=f"subset of {', '.join(DATASETS)} (default: all)")
    parser.add_argument("--curated", type=Path)
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    names = args.datasets or list(DATASETS)
    unknown = set(names) - set(DATASETS)
    if unknown:
        parser.error(f"unknown datasets: {sorted(unknown)}")
    if args.curated and len(names) != 1:
        parser.error("--curated requires exactly one dataset")
    for name in names:
        canonical = load_dataset(name)
        print(validate_standard(canonical, name, deep=args.deep))
        if args.curated:
            curated = ad.read_h5ad(args.curated)
            print(validate_curated(canonical, curated, name))


if __name__ == "__main__":
    main()
