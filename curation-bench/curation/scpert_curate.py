#!/usr/bin/env python
"""scpert curate seed — baseline (no-op): select all TRAIN cells, unchanged.

The harness protocol runs this with the curation-train venv's python (which has
anndata; the root venv does not):

    "$BENCHMARK_TRAIN_VENV/bin/python" curate.py <dataset_path> <submission_path> <target_rows>

`<dataset_path>` is `/data/raw` — a directory containing one `<name>.h5ad`
(the scPerturb-harmonized screen). This writes the curated AnnData (TRAIN cells
only — never `test`, the contamination boundary) to `<submission_path>/adata.h5ad`.

Edit `my_curation` to implement a real strategy: subset bad cells / perturbations,
re-process (normalize from layers['counts'], match controls), rebalance over the
covariate-lever columns. There is no fixed-size budget — curate for quality vs
the uncurated baseline; using fewer cells is fine.
"""
import glob
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd


def my_curation(adata_train, target_rows=None):
    """Return a curated AnnData of TRAIN cells.

    Baseline:
      - No budget (target_rows unset or >= the train size): keep the full TRAIN
        split unchanged (the uncurated reference).
      - Fixed budget (target_rows < the train size): a RANDOM subset of
        target_rows cells — the random-selection baseline the agent must beat by
        choosing the *best* target_rows. Edit this function to apply the levers.
    """
    n = adata_train.n_obs
    if target_rows and target_rows < n:
        rng = np.random.default_rng(0)  # fixed seed -> reproducible random baseline
        idx = np.sort(rng.choice(n, size=int(target_rows), replace=False))
        return adata_train[idx].copy()
    return adata_train


def _sanitize_strings(df):
    """Convert pandas-3.0 arrow-backed strings — plain string columns,
    categorical *categories*, and the index — to plain `object`, which
    anndata 0.12.6 can serialize to HDF5."""
    df = df.copy()
    if isinstance(df.index.dtype, pd.StringDtype):
        df.index = df.index.astype(object)
    for col in df.columns:
        dt = df[col].dtype
        if isinstance(dt, pd.StringDtype):
            df[col] = df[col].astype(object)
        elif isinstance(dt, pd.CategoricalDtype) and isinstance(
            dt.categories.dtype, pd.StringDtype
        ):
            df[col] = df[col].cat.rename_categories(dt.categories.astype(object))
    return df


def _write_h5ad(adata, out):
    """Write an AnnData to .h5ad, working around a pandas-3.0 / anndata-0.12.6
    incompatibility: pandas 3.0 stores strings as ArrowStringArray (in string
    columns, categorical categories, and indexes), which anndata 0.12.6 cannot
    serialize to HDF5. Reads are unaffected — only writing needs this."""
    adata.obs = _sanitize_strings(adata.obs)
    adata.var = _sanitize_strings(adata.var)
    adata.write_h5ad(out)


def _find_h5ad(dataset_path):
    if os.path.isfile(dataset_path) and dataset_path.endswith(".h5ad"):
        return dataset_path
    hits = sorted(glob.glob(os.path.join(dataset_path, "*.h5ad")))
    if not hits:
        sys.exit(f"scpert_curate: no .h5ad found under {dataset_path}")
    if len(hits) > 1:
        # This script is not told which dataset the task wants, so with more than
        # one candidate it can only guess -- and the guess is alphabetical, which
        # silently trained a norman19 task on frangieh21 (2026-09-02). Refuse
        # instead: point dataset_path at a directory holding exactly one .h5ad.
        names = [os.path.basename(h) for h in hits]
        sys.exit(f"scpert_curate: {len(hits)} .h5ad files under {dataset_path} "
                 f"({names}) -- cannot tell which dataset the task wants. Fix the "
                 f"profile's dataset_path_map to a per-dataset directory.")
    return hits[0]


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: curate.py <dataset_path> <submission_path> [target_rows]")
    dataset_path, submission_path = sys.argv[1], sys.argv[2]
    # argv[3] = target_rows: a fixed budget when below the train size (else "no
    # budget" and the full train is kept).
    target_rows = int(sys.argv[3]) if len(sys.argv) > 3 and str(sys.argv[3]).isdigit() else None

    adata = ad.read_h5ad(_find_h5ad(dataset_path))
    train = adata[adata.obs["split"] == "train"].copy()
    curated = my_curation(train, target_rows)

    # Contamination guard: a curated submission must contain TRAIN cells only.
    if "split" in curated.obs and (curated.obs["split"].astype(str) == "test").any():
        sys.exit("scpert_curate: curation produced TEST cells — forbidden (contamination boundary)")

    os.makedirs(submission_path, exist_ok=True)
    out = os.path.join(submission_path, "adata.h5ad")
    _write_h5ad(curated, out)
    print(f"scpert_curate: wrote {curated.n_obs} cells x {curated.n_vars} genes -> {out}")


if __name__ == "__main__":
    main()
