#!/usr/bin/env python
"""One-off: build the TRAIN-ONLY candidate pools for the scbatch / sccelltype / scpert domains.

Each new domain's agent sees a directory holding a single ``<dataset>.h5ad`` that is a
**pure row subset** of the canonical file restricted to ``obs['split'] == 'train'`` — the
same train-only-agent-view pattern scpert uses (so the hidden val/test cells never reach
the curation container). Everything else (``X``, ``layers``, every ``obs`` / ``var`` column,
``uns``) is preserved verbatim, because both packages' curated-artifact validators compare
a submission byte-for-byte (celltype) / within 1e-7 (batch) against the canonical rows it
selects. Any reprocessing here would make every downstream submission fail validation.

The one exception is scpert: its canonical ``uns['rank_genes_groups_cov']`` holds the top DE
genes of every (cell line, condition, perturbation) group, computed on ALL cells, so it names
the held-out test groups and their responding genes. It is dropped from the pool (DROP_UNS).
Nothing in the scpert package reads it (the metrics recompute DE genes on the eval split), and
the scpert submission check does not compare ``uns``.

Writes the physical files under DATA_ROOT ($CB_TRAIN_ONLY_ROOT) and, after each write, self-checks the whole pool through the package's OWN curated validator at 100%
retention. Run once, inside the scpert-native venv:

    python scripts/prepare_biotask_train_only.py

Idempotent: re-running overwrites the pools. Symlinks in ``local_data`` are created by the
caller (see the plan), not here.
"""
import os
import sys
from pathlib import Path

import anndata as ad
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("CB_TRAIN_ONLY_ROOT", REPO_ROOT / "artifacts" / "train_only_pools"))
BIOTASK_ROOT = Path(os.environ.get("CB_BIOTASK_ROOT", REPO_ROOT / "artifacts" / "biotask"))

# (domain, vendored-package source dir with data/*.h5ad, list of datasets)
SPECS = [
    ("scbatch", BIOTASK_ROOT / "biotask_sc_batch_integration",
     ["pancreas", "lung", "immune"]),
    ("sccelltype", BIOTASK_ROOT / "biotask_sc_celltype_annotation",
     ["pancreas_crosstech", "pbmc_crossprotocol", "pbmc_open_set"]),
    ("scpert", REPO_ROOT / "artifacts" / "curation-bench" / "local_data" / "scpert",
     ["norman19", "frangieh21", "mcfaline23", "jiang24"]),
]

# uns entries computed on all splits, removed from the train-only pool
DROP_UNS = {"scpert": ["rank_genes_groups_cov"]}


def _sanitize_strings(df):
    """pandas-3.0 ArrowStringArray -> object, so anndata can serialize to HDF5.
    Touches string/categorical columns + the index only; never numeric data."""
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
    adata.obs = _sanitize_strings(adata.obs)
    adata.var = _sanitize_strings(adata.var)
    adata.write_h5ad(out)


def _validate_scbatch(pkg_dir, name, pool_path):
    sys.path.insert(0, str(pkg_dir))
    try:
        from data.load import load_dataset          # noqa: E402
        from data.validate import validate_curated  # noqa: E402
        canonical = load_dataset(name)
        curated = ad.read_h5ad(pool_path)
        info = validate_curated(canonical, curated, name)
        return f"retention={info['train_retention']:.3f} batches={info['n_batches']} types={info['n_cell_types']}"
    finally:
        sys.path.remove(str(pkg_dir))
        for m in [k for k in sys.modules if k.split(".")[0] in ("data", "models", "metrics")]:
            del sys.modules[m]


def _validate_sccelltype(pkg_dir, name, pool_path):
    sys.path.insert(0, str(pkg_dir))
    try:
        from data.load import load_dataset               # noqa: E402
        from data.curated import validate_curated_train  # noqa: E402
        canonical = load_dataset(name)
        curated = ad.read_h5ad(pool_path)
        info = validate_curated_train(curated, canonical)
        return f"retention={info['retained_fraction']:.3f} n={info['n_curated']}"
    finally:
        sys.path.remove(str(pkg_dir))
        for m in [k for k in sys.modules if k.split(".")[0] in ("data", "models", "metrics")]:
            del sys.modules[m]


def _validate_scpert(pkg_dir, name, pool_path):
    pool = ad.read_h5ad(pool_path, backed="r")
    assert set(pool.obs["split"].astype(str)) == {"train"}, "non-train cells in the pool"
    leaked = [k for k in DROP_UNS["scpert"] if k in pool.uns]
    assert not leaked, f"full-data uns entries left in the pool: {leaked}"
    return f"n={pool.n_obs} uns={sorted(pool.uns)}"


VALIDATORS = {"scbatch": _validate_scbatch, "sccelltype": _validate_sccelltype, "scpert": _validate_scpert}


def _canonical_file(domain, src, name):
    return src / f"{name}.h5ad" if domain == "scpert" else src / "data" / f"{name}.h5ad"


def _out_dir(domain, name):
    # scpert pools keep the directory names the profiles already point at
    if domain == "scpert":
        return DATA_ROOT / f"scpert_train_only_local_data_{name}"
    return DATA_ROOT / f"{domain}_train_only_{name}"


def main():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    for domain, src, datasets in SPECS:
        for name in datasets:
            adata = ad.read_h5ad(_canonical_file(domain, src, name))
            train = adata[adata.obs["split"].astype(str) == "train"].copy()
            for key in DROP_UNS.get(domain, []):
                train.uns.pop(key, None)
            out_dir = _out_dir(domain, name)
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{name}.h5ad"
            _write_h5ad(train, out)
            # self-check via the package's OWN curated validator (100% retention pool)
            detail = VALIDATORS[domain](src, name, out)
            print(f"[OK] {domain:10s} {name:20s} train={train.n_obs:7d} -> {out}  |  {detail}")


if __name__ == "__main__":
    main()
