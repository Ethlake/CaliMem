#!/usr/bin/env python
"""sccelltype curate seed — random-budget baseline with group-floor repair.

The harness runs this with the train venv's python (which has anndata):

    "$BENCHMARK_TRAIN_VENV/bin/python" curate.py <dataset_path> <submission_path> <target_rows>

`<dataset_path>` is `/data/raw` — a dir with one train-only `<name>.h5ad`. This writes the
curated AnnData (a **pure row SUBSET** of TRAIN cells) to `<submission_path>/adata.h5ad`.

HARD CONTRACT (enforced by the frozen annotation validator at eval time): a curated artifact is a
row subset of canonical train, matched on `obs['source_index']`, and NOTHING ELSE. You may only
DROP cells. `X`, `layers`, every `obs` and `var` column, and `uns` are immutable — do NOT
renormalize, recompute, relabel, add columns, or touch the gene axis. Support floor (from the
package): every `cell_type` keeps >=3 cells (or all of them, when the canonical group is
smaller). There is no retention-fraction floor here.

Baseline: a random `target_rows` subset, with a floor-repair pass so the random draw can never
drop a batch/cell_type below its minimum. Edit `my_curation` to select the BEST `target_rows`.
"""
import glob
import math
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd

# (obs column, minimum cells per group) — the sccelltype curated-artifact floors.
_FLOORS = [("cell_type", 3)]


def _floor_repair_subset(adata_train, target_rows, floors, seed=0):
    """Return indices of a `target_rows` subset that satisfies every group floor.

    Floor-first: reserve min(floor, available) cells for every group (guarantees the floors
    and feasibility), then random-fill the remainder up to exactly target_rows. Assumes the
    reserved cells number <= target_rows (true here: the floors sum to a few hundred cells,
    target_rows is thousands)."""
    n = adata_train.n_obs
    rng = np.random.default_rng(seed)
    if not target_rows or target_rows >= n:
        return np.arange(n)
    obs = adata_train.obs
    selected: set[int] = set()
    for col, minimum in floors:
        if col not in obs:
            continue
        vals = obs[col].astype(str).to_numpy()
        for g in np.unique(vals):
            gi = np.where(vals == g)[0]
            need = min(int(minimum), len(gi))
            have = sum(1 for i in gi if i in selected)
            if have < need:
                cand = [int(i) for i in gi if int(i) not in selected]
                rng.shuffle(cand)
                selected.update(cand[: need - have])
    if len(selected) > target_rows:
        # Floors alone exceed the budget — not expected at these sizes. Keep the floor cells
        # (a valid artifact) rather than break a group; log and return them.
        print(f"sccelltype_curate: WARNING floors need {len(selected)} > target_rows {target_rows}; "
              f"submitting the floor set", file=sys.stderr)
        return np.sort(np.fromiter(selected, dtype=int))
    remaining = [i for i in range(n) if i not in selected]
    rng.shuffle(remaining)
    fill = target_rows - len(selected)
    selected.update(remaining[:fill])
    return np.sort(np.fromiter(selected, dtype=int))


def _default_feature_mask(adata):
    """Set the gene mask (`var['curation_selected']`) to the canonical HVG panel = the identity
    (no feature curation) default. The frozen recipe runs on `--features curated`, so the
    submission MUST carry this boolean mask (>=1 gene). Editing it IS the feature lever
    (Group C levers C9-C12); leaving it as the HVG panel reproduces the uncurated baseline."""
    adata.var["curation_selected"] = adata.var["highly_variable"].astype(bool).to_numpy()
    return adata


def my_curation(adata_train, target_rows=None):
    """Return a curated AnnData of TRAIN cells (a row subset + a gene mask).

    Baseline: a RANDOM subset of exactly `target_rows` cells (fixed seed), floor-repaired so
    no cell_type falls below its minimum, plus the identity HVG feature mask. Beat it by
    selecting the BEST subset and/or a better gene mask."""
    idx = _floor_repair_subset(adata_train, target_rows, _FLOORS, seed=0)
    return _default_feature_mask(adata_train[idx].copy())


def _sanitize_strings(df):
    """pandas-3.0 ArrowStringArray -> object so anndata can serialize to HDF5. Touches
    string/categorical columns + index only; never numeric data (X/layers stay byte-exact)."""
    df = df.copy()
    if isinstance(df.index.dtype, pd.StringDtype):
        df.index = df.index.astype(object)
    for col in df.columns:
        dt = df[col].dtype
        if isinstance(dt, pd.StringDtype):
            df[col] = df[col].astype(object)
        elif isinstance(dt, pd.CategoricalDtype) and isinstance(dt.categories.dtype, pd.StringDtype):
            df[col] = df[col].cat.rename_categories(dt.categories.astype(object))
    return df


def _write_h5ad(adata, out):
    """Write .h5ad working around a pandas-3.0 / anndata HDF5 arrow-string quirk. Only obs/var
    string columns are sanitized; X and layers are untouched so their values stay immutable."""
    adata.obs = _sanitize_strings(adata.obs)
    adata.var = _sanitize_strings(adata.var)
    adata.write_h5ad(out)


def _find_h5ad(dataset_path):
    if os.path.isfile(dataset_path) and dataset_path.endswith(".h5ad"):
        return dataset_path
    hits = sorted(glob.glob(os.path.join(dataset_path, "*.h5ad")))
    if not hits:
        sys.exit(f"sccelltype_curate: no .h5ad found under {dataset_path}")
    return hits[0]


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: curate.py <dataset_path> <submission_path> [target_rows]")
    dataset_path, submission_path = sys.argv[1], sys.argv[2]
    target_rows = int(sys.argv[3]) if len(sys.argv) > 3 and str(sys.argv[3]).isdigit() else None

    adata = ad.read_h5ad(_find_h5ad(dataset_path))
    train = adata[adata.obs["split"].astype(str) == "train"].copy() if "split" in adata.obs else adata
    curated = my_curation(train, target_rows)

    if "split" in curated.obs and set(curated.obs["split"].astype(str)) - {"train"}:
        sys.exit("sccelltype_curate: curation produced non-train cells — forbidden (contamination boundary)")

    os.makedirs(submission_path, exist_ok=True)
    out = os.path.join(submission_path, "adata.h5ad")
    _write_h5ad(curated, out)
    print(f"sccelltype_curate: wrote {curated.n_obs} cells x {curated.n_vars} genes -> {out}")


if __name__ == "__main__":
    main()
