"""Validation of the benchmark's AnnData contract."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
from scipy import sparse

from .configs import DATASETS, DatasetConfig, get_config
from .load import dataset_path
from .load import task_config


REQUIRED_OBS = {
    "cell_type",
    "cell_type_original",
    "evaluation_label",
    "cell_type_coarse",
    "cell_ontology_id",
    "is_unknown",
    "study",
    "protocol",
    "batch",
    "donor",
    "split",
    "ncounts",
    "ngenes",
    "percent_mito",
    "percent_ribo",
    "label_confidence",
    "source_index",
    "source_barcode",
}
REQUIRED_VAR = {"ncounts", "ncells", "highly_variable", "n_sources"}


def _finite_sparse(matrix: Any) -> bool:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    return bool(np.isfinite(values).all())


def _nonnegative(matrix: Any) -> bool:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    return bool((values >= 0).all())


def validate_adata(
    adata: ad.AnnData,
    config: DatasetConfig | str,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Validate one in-memory dataset and return a compact report.

    Validation is deliberately independent of model code.  It checks split
    isolation, the declared relationship between the split and the group axis,
    label coverage, raw/source layer claims, and the fixed feature axis in
    addition to ordinary AnnData shape invariants.
    """

    if isinstance(config, str):
        config = get_config(config)
    errors: list[str] = []
    warnings: list[str] = []

    missing_obs = sorted(REQUIRED_OBS.difference(adata.obs.columns))
    missing_var = sorted(REQUIRED_VAR.difference(adata.var.columns))
    if missing_obs:
        errors.append(f"missing obs columns: {missing_obs}")
    if missing_var:
        errors.append(f"missing var columns: {missing_var}")
    if not adata.obs_names.is_unique:
        errors.append("obs_names are not unique")
    if not adata.var_names.is_unique:
        errors.append("var_names are not unique")
    if adata.obs_names.name != "cell_barcode":
        errors.append("obs.index.name must be 'cell_barcode'")
    if not sparse.isspmatrix_csr(adata.X):
        errors.append("X must be sparse CSR")
    if not _finite_sparse(adata.X) or not _nonnegative(adata.X):
        errors.append("X must contain finite, nonnegative normalized expression")

    raw_layer = adata.uns.get("schema", {}).get("authoritative_layer")
    if not raw_layer or raw_layer not in adata.layers:
        errors.append("schema.authoritative_layer must name an existing layer")
    else:
        if set(adata.layers.keys()) != {raw_layer}:
            errors.append("canonical layers must contain only the authoritative layer")
        matrix = adata.layers[raw_layer]
        if not sparse.isspmatrix_csr(matrix):
            errors.append(f"layers[{raw_layer!r}] must be sparse CSR")
        if not _finite_sparse(matrix) or not _nonnegative(matrix):
            errors.append(f"layers[{raw_layer!r}] must be finite and nonnegative")
        claimed_raw = bool(adata.uns.get("schema", {}).get("raw_integer_counts", False))
        values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
        is_integer = bool(np.allclose(values, np.rint(values), atol=1e-6))
        if claimed_raw and not is_integer:
            errors.append("dataset claims raw integer counts but authoritative layer is noninteger")

    if not missing_obs:
        observed_splits = set(adata.obs["split"].astype(str))
        expected_splits = {"train", "val", "test"}
        if observed_splits != expected_splits:
            errors.append(f"split values are {sorted(observed_splits)}, expected train/val/test")
        split_counts = adata.obs["split"].value_counts()
        if (split_counts <= 0).any():
            errors.append("every split must contain at least one cell")
        train = adata.obs["split"].astype(str).eq("train")
        if not adata.obs["source_index"].astype(str).is_unique:
            errors.append("source_index must be globally unique")
        confidence = adata.obs["label_confidence"].to_numpy(dtype=float)
        if not (np.isfinite(confidence).all() and ((confidence >= 0) & (confidence <= 1)).all()):
            errors.append("label_confidence must be finite and lie in [0, 1]")
        train_labels = set(adata.obs.loc[train, config.label_key].astype(str))
        eval_labels = set(adata.obs.loc[~train, config.evaluation_label_key].astype(str))
        if config.is_open_set:
            if config.unknown_label in train_labels:
                errors.append("open-set unknown label must be absent from training labels")
            if config.unknown_label not in eval_labels:
                errors.append("open-set validation/test must contain unknown cells")
            unknown_original = set(
                adata.obs.loc[adata.obs["is_unknown"].astype(bool), "cell_type_original"].astype(str)
            )
            leaked = unknown_original.intersection(train_labels)
            if leaked:
                errors.append(f"unknown source labels leaked into train: {sorted(leaked)}")
            expected_unknown = (
                adata.obs[config.evaluation_label_key].astype(str).eq(config.unknown_label)
            )
            if not np.array_equal(
                expected_unknown.to_numpy(), adata.obs["is_unknown"].astype(bool).to_numpy()
            ):
                errors.append("is_unknown must exactly match the unknown evaluation label")
            if not adata.obs.loc[expected_unknown, "split"].astype(str).eq("test").all():
                errors.append("open-set unknown populations must be test-only")
            if expected_unknown.loc[
                adata.obs["split"].astype(str).eq("val")
            ].any():
                errors.append("open-set unknown must be absent from validation")
            if not expected_unknown.loc[
                adata.obs["split"].astype(str).eq("test")
            ].any():
                errors.append("open-set unknown must be present in test")
        else:
            missing_train = eval_labels.difference(train_labels)
            if missing_train:
                errors.append(f"closed-set eval labels absent from train: {sorted(missing_train)}")
            if adata.obs["is_unknown"].astype(bool).any():
                errors.append("closed-set dataset contains is_unknown=True")

        pairs = adata.obs.groupby("source_index", observed=True)["split"].nunique()
        if (pairs > 1).any():
            errors.append("a source_index appears in more than one split")

        # The package's central claim is that a split is a scientific unit, not a
        # random convenience split. Without this assertion a rebuild that quietly
        # substituted a stratified random split would satisfy every other check.
        groups = adata.obs[config.group_key].astype(str)
        split_values = adata.obs["split"].astype(str)
        if config.group_split_rule == "partition":
            straddling = split_values.groupby(groups, observed=True).nunique()
            offenders = sorted(straddling.index[straddling > 1])
            if offenders:
                errors.append(
                    f"split does not partition {config.group_key}: {offenders}"
                )
        elif config.group_split_rule == "train_holdout":
            shared = sorted(
                set(groups[split_values == "train"]).intersection(
                    groups[split_values != "train"]
                )
            )
            if shared:
                errors.append(
                    f"train and evaluation share {config.group_key}: {shared}"
                )
        elif config.group_split_rule == "within_group":
            if groups.nunique() != 1:
                errors.append(
                    f"'within_group' splitting requires exactly one {config.group_key}"
                )
        else:
            errors.append(f"unknown group_split_rule: {config.group_split_rule!r}")

        if not missing_var and raw_layer in adata.layers:
            train_matrix = adata.layers[raw_layer][train.to_numpy()]
            full_matrix = adata.layers[raw_layer]
            row_sums = np.asarray(full_matrix.sum(axis=1)).ravel()
            if not np.allclose(
                row_sums, adata.obs["ncounts"].to_numpy(dtype=float), rtol=0, atol=1e-4
            ):
                errors.append("obs.ncounts does not match the authoritative layer")
            if not np.array_equal(
                full_matrix.getnnz(axis=1), adata.obs["ngenes"].to_numpy()
            ):
                errors.append("obs.ngenes does not match the authoritative layer")
            # R's `make.names` rewrites 'MT-CO1' as 'MT.CO1' in every matrix
            # exported from R, so the separator is canonicalised before any
            # prefix test. See FORMAT.md; the same convention silently breaks
            # marker-list-based curation levers.
            canonical_genes = np.char.replace(
                np.char.upper(np.asarray(adata.var_names, dtype=str)), ".", "-"
            )
            mito = np.char.startswith(canonical_genes, "MT-")
            ribo = np.char.startswith(canonical_genes, "RPS") | np.char.startswith(
                canonical_genes, "RPL"
            )
            # The regression guard deliberately does NOT reuse `mito` above.
            # The historical bug was that prepare.py and validate.py applied the
            # *same* broken prefix test, so a guard derived from the shared mask
            # agrees with a zeroed column and stays silent. Spelling both
            # separators out here keeps the guard alive even if the
            # canonicalisation is ever dropped again.
            upper_genes = np.char.upper(np.asarray(adata.var_names, dtype=str))
            mito_symbols = np.char.startswith(upper_genes, "MT-") | np.char.startswith(
                upper_genes, "MT."
            )
            if mito_symbols.any() and not (
                adata.obs["percent_mito"].to_numpy(dtype=float) > 0
            ).any():
                errors.append(
                    "percent_mito is 0.0 for every cell although the feature axis "
                    "carries mitochondrial genes"
                )
            for column, gene_mask in (("percent_mito", mito), ("percent_ribo", ribo)):
                numerator = (
                    np.asarray(full_matrix[:, gene_mask].sum(axis=1)).ravel()
                    if gene_mask.any()
                    else np.zeros(adata.n_obs)
                )
                expected_fraction = np.divide(
                    numerator,
                    row_sums,
                    out=np.zeros(adata.n_obs, dtype=float),
                    where=row_sums > 0,
                ) * 100.0
                if not np.allclose(
                    expected_fraction,
                    adata.obs[column].to_numpy(dtype=float),
                    rtol=0,
                    atol=1e-4,
                ):
                    errors.append(f"obs.{column} does not match the authoritative layer")

            expected_x = full_matrix.astype(np.float32, copy=True)
            scale = np.divide(
                10_000.0,
                row_sums,
                out=np.zeros_like(row_sums, dtype=float),
                where=row_sums > 0,
            )
            expected_x.data *= np.repeat(
                scale.astype(np.float32), np.diff(expected_x.indptr)
            )
            np.log1p(expected_x.data, out=expected_x.data)
            difference = adata.X - expected_x
            difference.eliminate_zeros()
            if difference.nnz and np.max(np.abs(difference.data)) > 1e-5:
                errors.append("X does not match schema-declared log1p(CP10k)")
            observed_sums = np.asarray(train_matrix.sum(axis=0)).ravel()
            if not np.allclose(
                observed_sums,
                adata.var["ncounts"].to_numpy(),
                rtol=0,
                atol=1e-4,
            ):
                errors.append("var.ncounts is not computed from training rows only")
            if not np.array_equal(
                train_matrix.getnnz(axis=0), adata.var["ncells"].to_numpy()
            ):
                errors.append("var.ncells is not computed from training rows only")
            source_values = adata.obs.loc[train, config.group_key].astype(str).to_numpy()
            source_presence = np.zeros(adata.n_vars, dtype=np.int16)
            for source in sorted(set(source_values)):
                source_presence += (
                    train_matrix[source_values == source].getnnz(axis=0) > 0
                ).astype(np.int16)
            if not np.array_equal(source_presence, adata.var["n_sources"].to_numpy()):
                errors.append("var.n_sources is not computed from training groups only")

            train_x = adata.X[train.to_numpy()]
            mean = np.asarray(train_x.mean(axis=0)).ravel()
            second = np.asarray(train_x.power(2).mean(axis=0)).ravel()
            variance = np.maximum(second - mean**2, 0)
            dispersion = np.divide(
                variance, mean, out=np.zeros_like(variance), where=mean > 0
            )
            ranking_score = dispersion.copy()
            ranking_score[mean <= 0] = -np.inf
            n_hvg = min(2_000, adata.n_vars, int(np.count_nonzero(mean)))
            expected_hvg = np.zeros(adata.n_vars, dtype=bool)
            order = np.lexsort((adata.var_names.astype(str).to_numpy(), -ranking_score))
            expected_hvg[order[:n_hvg]] = True
            if not np.array_equal(
                expected_hvg, adata.var["highly_variable"].astype(bool).to_numpy()
            ):
                errors.append("var.highly_variable is not the deterministic train-only selection")

    schema = adata.uns.get("schema", {})
    required_schema = {
        "format_version",
        "dataset_name",
        "task_type",
        "authoritative_layer",
        "raw_integer_counts",
        "X_representation",
        "feature_names",
        "n_highly_variable",
        "split_source",
        "split_counts",
        "source_files",
        "source_record",
        "source_checksum",
        "var_statistics_scope",
        "ontology_name",
        "ontology_release",
        "ontology_source",
        "ontology_mapping_version",
    }
    missing_schema = sorted(required_schema.difference(schema))
    if missing_schema:
        errors.append(f"missing schema fields: {missing_schema}")
    if schema.get("dataset_name") != config.name:
        errors.append("schema.dataset_name does not match registry")
    if schema.get("task_type") != config.task_type:
        errors.append("schema.task_type does not match registry")
    if dict(adata.uns.get("task_config", {})) != task_config(config.name):
        errors.append("uns.task_config does not match the frozen registry")
    if schema.get("var_statistics_scope") != "train_only":
        errors.append("schema.var_statistics_scope must be 'train_only'")
    expected_ontology = {
        "ontology_name": "Cell Ontology",
        "ontology_release": "v2026-03-26",
        "ontology_source": (
            "https://github.com/obophenotype/cell-ontology/releases/tag/v2026-03-26"
        ),
        "ontology_mapping_version": "manual-cl-mapping-v2",
    }
    for key, expected in expected_ontology.items():
        if schema.get(key) != expected:
            errors.append(f"schema.{key} does not match the frozen ontology provenance")
    if "split_counts" in schema and {
        str(k): int(v) for k, v in adata.obs["split"].value_counts().items()
    } != {str(k): int(v) for k, v in schema["split_counts"].items()}:
        errors.append("schema.split_counts does not match obs")
    if "n_highly_variable" in schema and int(schema["n_highly_variable"]) != min(
        2_000, adata.n_vars, int(np.count_nonzero(np.asarray(adata.X[adata.obs["split"].astype(str).eq("train").to_numpy()].mean(axis=0)).ravel()))
    ):
        errors.append("schema.n_highly_variable does not match the fixed train-only rule")
    if "feature_names" not in schema or list(adata.var_names) != list(
        schema.get("feature_names", [])
    ):
        errors.append("schema.feature_names does not exactly match var_names")

    report = {
        "dataset": config.name,
        "shape": [int(adata.n_obs), int(adata.n_vars)],
        "split_counts": (
            {str(k): int(v) for k, v in adata.obs["split"].value_counts().items()}
            if "split" in adata.obs
            else {}
        ),
        "errors": errors,
        "warnings": warnings,
        "valid": not errors,
    }
    if strict and errors:
        raise ValueError("; ".join(errors))
    return report


def validate_file(path: str | Path, name: str, *, strict: bool = True) -> dict[str, Any]:
    adata = ad.read_h5ad(path)
    return validate_adata(adata, name, strict=strict)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    names = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for name in names:
        report = validate_file(dataset_path(name, args.data_dir), name)
        print(f"[valid] {name}: {report['shape']} {report['split_counts']}")


if __name__ == "__main__":
    main()
