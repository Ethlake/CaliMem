"""Create deterministic split-bearing H5ADs without changing source expression values."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .load import DATASETS, ROOT, path, source_path, task_config

CONFIG = json.loads((ROOT / "configs" / "datasets.json").read_text(encoding="utf-8"))

#: Harmonized column names this builder writes. Any source column of the same name is
#: preserved under `source_<name>` rather than being silently overwritten.
HARMONIZED_OBS = ("dataset", "batch", "cell_type", "split", "source_cell_id")

#: A cell type needs at least this many cells before it can be represented in all three
#: splits. Below it, the type stays train-only and is excluded from the scored label space.
MIN_CELLS_FOR_SPLIT_COVERAGE = 3


def _hash_order(cell_ids, dataset: str, seed: int) -> np.ndarray:
    digests = np.array(
        [hashlib.sha256(f"{seed}|{dataset}|{value}".encode()).digest() for value in cell_ids],
        dtype="|S32",
    )
    return np.argsort(digests, kind="stable")


def _allocate(n: int) -> tuple[int, int]:
    n_val = max(1, int(round(n * CONFIG["split_ratios"]["val"])))
    n_test = max(1, int(round(n * CONFIG["split_ratios"]["test"])))
    while n_val + n_test >= n:
        if n_test >= n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break
    return n_val, n_test


def stable_splits(obs: pd.DataFrame, dataset: str, seed: int) -> pd.Categorical:
    """Stratify by (batch, cell type), then guarantee per-label split coverage.

    The primary pass stratifies on `(batch, cell_type)` so every batch keeps its
    composition in all three splits. Strata smaller than three cells cannot be split and
    stay train-only.

    That alone is not enough. A rare type scattered thinly across many batches lands in
    only-tiny strata and therefore never reaches `val` or `test` -- pancreas's `t_cell`
    (7 cells over four strata of <=2) disappeared from the scored cohort entirely while the
    dataset still advertised 14 cell types and the curated-artifact validator still
    required every curator to retain cells of a type that could never be measured. The
    second pass re-stratifies any such label by LABEL ALONE, which costs a little batch
    balance for that one type and buys back its measurability.
    """
    result = np.full(len(obs), "train", dtype=object)
    frame = pd.DataFrame(
        {
            "position": np.arange(len(obs)),
            "batch": obs["batch"].astype(str).to_numpy(),
            "cell_type": obs["cell_type"].astype(str).to_numpy(),
            "cell_id": obs.index.astype(str).to_numpy(),
        }
    )
    for _, group in frame.groupby(["batch", "cell_type"], sort=True, observed=True):
        positions = group["position"].to_numpy()
        if len(positions) < MIN_CELLS_FOR_SPLIT_COVERAGE:
            continue
        ordered = positions[_hash_order(group["cell_id"], dataset, seed)]
        n_val, n_test = _allocate(len(ordered))
        result[ordered[:n_val]] = "val"
        result[ordered[n_val : n_val + n_test]] = "test"

    rescued: list[str] = []
    for label, group in frame.groupby("cell_type", sort=True, observed=True):
        positions = group["position"].to_numpy()
        present = set(result[positions])
        if len(positions) < MIN_CELLS_FOR_SPLIT_COVERAGE or {"val", "test"}.issubset(present):
            continue
        ordered = positions[_hash_order(group["cell_id"], dataset, seed)]
        n_val, n_test = _allocate(len(ordered))
        result[ordered] = "train"
        result[ordered[:n_val]] = "val"
        result[ordered[n_val : n_val + n_test]] = "test"
        rescued.append(str(label))
    if rescued:
        print(f"[split] label-level fallback applied to: {sorted(rescued)}")
    return pd.Categorical(result, categories=["train", "val", "test"], ordered=True)


def _moments(matrix, row_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = matrix[row_mask]
    if sparse.issparse(selected):
        selected = selected.tocsr()
        sums = np.asarray(selected.sum(axis=0)).ravel().astype(np.float64)
        squared = selected.copy()
        squared.data = squared.data.astype(np.float64, copy=False) ** 2
        sumsq = np.asarray(squared.sum(axis=0)).ravel()
        detected = np.asarray((selected != 0).sum(axis=0)).ravel().astype(np.int64)
    else:
        selected = np.asarray(selected)
        sums = np.zeros(selected.shape[1], dtype=np.float64)
        sumsq = np.zeros_like(sums)
        detected = np.zeros(selected.shape[1], dtype=np.int64)
        for start in range(0, selected.shape[0], 512):
            chunk = np.asarray(selected[start : start + 512], dtype=np.float64)
            sums += chunk.sum(axis=0)
            sumsq += np.square(chunk).sum(axis=0)
            detected += np.count_nonzero(chunk, axis=0)
    n = int(row_mask.sum())
    mean = sums / max(n, 1)
    variance = np.maximum(sumsq / max(n, 1) - mean**2, 0.0)
    return mean, variance, detected


def _count_audit(matrix, batches: np.ndarray) -> dict:
    """Audit the counts layer, weighting by NONZERO entries and reporting per batch.

    A fraction taken over the full dense grid is diluted ~8x by structural zeros on these
    matrices, which made a layer that is 92% noninteger among observed values look like a
    12% problem. The per-batch breakdown is what actually matters: it shows that lung's
    "counts" layer has no integers at all in 12 of its 16 batches, i.e. those blocks are
    normalized expression rather than counts.
    """

    def _stats(block) -> tuple[int, int, float]:
        if sparse.issparse(block):
            values = block.tocsr().data
        else:
            values = np.asarray(block).ravel()
            values = values[values != 0]
        if values.size == 0:
            return 0, 0, 0.0
        noninteger = int(np.count_nonzero(np.abs(values - np.rint(values)) > 1e-6))
        return int(values.size), noninteger, float(values.min())

    nonzero_total, nonzero_noninteger, minimum = _stats(matrix)
    grid_total = int(np.prod(matrix.shape))
    per_batch = {}
    for value in sorted(np.unique(np.asarray(batches).astype(str)).tolist()):
        mask = np.asarray(batches).astype(str) == value
        size, noninteger, _ = _stats(matrix[mask])
        per_batch[value] = {
            "nonzero_entries": size,
            "noninteger_fraction_nonzero": float(noninteger / max(size, 1)),
        }
    return {
        "all_nonnegative": bool(minimum >= 0),
        "all_integer": bool(nonzero_noninteger == 0),
        "noninteger_fraction_grid": float(nonzero_noninteger / max(grid_total, 1)),
        "noninteger_fraction_nonzero": float(nonzero_noninteger / max(nonzero_total, 1)),
        "per_batch": per_batch,
        "batches_with_zero_integer_values": sorted(
            key for key, value in per_batch.items()
            if value["noninteger_fraction_nonzero"] > 0.999
        ),
    }


def _preserve(adata: ad.AnnData, name: str) -> list[str]:
    """Move source columns that collide with a harmonized name to `source_<name>`.

    Assigning `obs['dataset']` unconditionally destroyed lung's real cohort covariate
    (`10x_Biopsy` / `10x_Transplant` / `Dropseq_transplant`), which is exactly the kind of
    nested experimental structure a curation agent is supposed to be able to balance over.
    """
    preserved = []
    for column in HARMONIZED_OBS:
        if column in adata.obs:
            target = f"source_{column}"
            if target in adata.obs:
                raise ValueError(
                    f"{name}: cannot preserve obs[{column!r}] because obs[{target!r}] already exists"
                )
            adata.obs[target] = adata.obs[column]
            preserved.append(column)
            print(f"[preserve] {name}: obs[{column!r}] -> obs[{target!r}]")
    return preserved


def _to_csr(matrix):
    """Store sparse when it actually saves space; CSR round-trips float32 bit-exactly."""
    if sparse.issparse(matrix):
        return matrix.tocsr()
    values = np.asarray(matrix)
    density = float(np.count_nonzero(values)) / max(values.size, 1)
    return sparse.csr_matrix(values) if density < 0.5 else values


def prepare(name: str, *, force: bool = False) -> Path:
    cfg = task_config(name)
    source = source_path(name)
    output = path(name)
    if not source.exists():
        raise FileNotFoundError(f"missing source file {source}; run `python -m data.download_data {name}`")
    if output.exists() and not force:
        raise FileExistsError(f"{output} already exists; pass --force to rebuild")
    print(f"[load] {name}: {source}")
    adata = ad.read_h5ad(source)
    expected = tuple(cfg["expected_shape"])
    if adata.shape != expected:
        raise ValueError(f"{name}: source shape {adata.shape}, expected {expected}")
    if "counts" not in adata.layers:
        raise ValueError(f"{name}: source lacks required layers['counts']")

    batch_values = adata.obs[cfg["batch_source"]].astype(str).to_numpy()
    label_values = adata.obs[cfg["label_source"]].astype(str).to_numpy()
    preserved = _preserve(adata, name)

    original_ids = adata.obs_names.astype(str)
    adata.obs["source_cell_id"] = original_ids
    adata.obs_names = pd.Index([f"{name}:{value}" for value in original_ids], name="cell_id")
    adata.obs["dataset"] = pd.Categorical([name] * adata.n_obs)
    adata.obs["batch"] = pd.Categorical(batch_values)
    adata.obs["cell_type"] = pd.Categorical(label_values)
    adata.obs["split"] = stable_splits(adata.obs, name, int(CONFIG["split_seed"]))

    train_mask = adata.obs["split"].to_numpy() == "train"
    mean, variance, detected = _moments(adata.X, train_mask)
    dispersion = variance / np.maximum(mean, 1e-8)
    eligible = np.isfinite(dispersion) & (detected > 0)
    dispersion[~eligible] = -1.0
    gene_names = adata.var_names.astype(str).to_numpy()
    order = np.lexsort((gene_names, -dispersion))
    n_hvg = min(int(CONFIG["n_highly_variable"]), int(eligible.sum()))
    hvg = np.zeros(adata.n_vars, dtype=bool)
    hvg[order[:n_hvg]] = True
    adata.var["source_gene_id"] = adata.var_names.astype(str)
    adata.var["highly_variable"] = hvg
    adata.var["hvg_score"] = dispersion.astype(np.float32)
    adata.var["train_mean"] = mean.astype(np.float32)
    adata.var["train_variance"] = variance.astype(np.float32)
    adata.var["train_n_cells"] = detected.astype(np.int32)
    adata.var_names.name = "gene_id"

    adata.X = _to_csr(adata.X)
    adata.layers["counts"] = _to_csr(adata.layers["counts"])

    audit = _count_audit(adata.layers["counts"], batch_values)
    split_counts = {
        key: int((adata.obs["split"].astype(str) == key).sum()) for key in ("train", "val", "test")
    }
    split_digest = hashlib.sha256()
    for cell_id, value in zip(adata.obs_names, adata.obs["split"].astype(str)):
        split_digest.update(f"{cell_id}={value}\n".encode("utf-8"))
    scored_labels = sorted(
        str(label)
        for label, group in adata.obs.groupby(adata.obs["cell_type"].astype(str), observed=True)
        if {"val", "test"}.issubset(set(group["split"].astype(str)))
    )
    adata.uns["schema"] = {
        "name": "sc_batch_integration",
        "version": CONFIG["schema_version"],
        "dataset": name,
        "source_filename": cfg["source_file"],
        "source_batch_column": cfg["batch_source"],
        "source_label_column": cfg["label_source"],
        "preserved_source_columns": preserved,
        "default_expression": "X (source-normalized expression; values unchanged)",
        "counts_semantics": cfg["counts_semantics"],
        "count_audit": audit,
        "allow_count_models": bool(
            cfg["allow_count_models"] and audit["all_integer"] and audit["all_nonnegative"]
        ),
        "split_source": (
            "constructed by this package (no upstream split exists for these atlases): "
            "SHA-256 order within (batch, cell_type), 70/15/15, with a label-level fallback "
            "so every cell type with >=3 cells is present in val and test"
        ),
        "split_method": "SHA-256 order within (batch, cell_type), 70/15/15; label-level fallback for coverage",
        "split_seed": int(CONFIG["split_seed"]),
        "split_counts": split_counts,
        "split_sha256": split_digest.hexdigest(),
        "min_cells_for_split_coverage": MIN_CELLS_FOR_SPLIT_COVERAGE,
        "scored_cell_types": scored_labels,
        "n_scored_cell_types": len(scored_labels),
        "n_highly_variable": int(hvg.sum()),
        "label_visibility": "cell_type is scorer-only for val/test and must be stripped before model invocation",
        "curation_boundary": "training cells only; immutable values and gene axis",
    }
    adata.uns["split_counts"] = split_counts
    adata.strings_to_categoricals()
    print(
        f"[write] {name}: {output} {adata.shape}, splits={split_counts}, "
        f"scored cell types={len(scored_labels)}/{adata.obs['cell_type'].nunique()}"
    )
    # Atomic: write to *.part, reopen and validate, then replace. A crash mid-write must
    # never leave a truncated release artifact where the real one was.
    temporary = output.with_suffix(output.suffix + ".part")
    adata.write_h5ad(temporary, compression="gzip")
    from .validate import validate_standard

    validate_standard(ad.read_h5ad(temporary), name, deep=True)
    os.replace(temporary, output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help=f"subset of {', '.join(DATASETS)} (default: all)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    unknown = set(args.datasets) - set(DATASETS)
    if unknown:
        parser.error(f"unknown datasets: {sorted(unknown)}")
    for name in args.datasets or DATASETS:
        prepare(name, force=args.force)


if __name__ == "__main__":
    main()
