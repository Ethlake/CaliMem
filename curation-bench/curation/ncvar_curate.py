#!/usr/bin/env python
"""ncvar seed curation — a RANDOM, floor-safe subset of exactly target_rows TRAIN variants.

    python curate.py <dataset_path> <submission_path> <target_rows>

<dataset_path> is the train-only pool dir (one <dataset>.parquet). Writes
<submission_path>/curated.parquet.

The action space in this domain is ONE axis: which training rows to keep. Rows may only be
DROPPED — every value, column, dtype and the column order are immutable, and there is no
feature mask. Two independent budgets must both be satisfied:

  * curation-bench: EXACTLY target_rows rows (submit rejects anything else)
  * the package's own curated-artifact floors (data/validate.py): >=10%% of canonical train,
    >=100 positives, >=100 negatives, and >=5 chromosomes (capped at what canonical train
    actually has, so a single-chromosome training split stays curatable).

This seed anchors those floors explicitly rather than trusting a uniform draw: it takes one
row per chromosome, then tops up positives and negatives to their floors, then fills the rest
at random. The positive rate of the result is therefore close to — but not exactly — the
canonical rate; the actual composition is printed so iter1 is a self-describing reference.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0
MIN_POSITIVES = 100
MIN_NEGATIVES = 100
MIN_CHROMOSOMES = 5


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit("usage: curate.py <dataset_path> <submission_path> <target_rows>")
    dataset_path, submission_path, target_rows = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])

    hits = sorted(dataset_path.glob("*.parquet")) if dataset_path.is_dir() else [dataset_path]
    if not hits:
        sys.exit(f"curate: no .parquet under {dataset_path}")
    pool = pd.read_parquet(hits[0])
    if "split" in pool.columns:
        pool = pool[pool["split"] == "train"]
    if len(pool) < target_rows:
        sys.exit(f"curate: pool has {len(pool)} train rows, need {target_rows}")

    rng = np.random.default_rng(SEED)
    shuffled = pool.iloc[rng.permutation(len(pool))]
    # The package caps the chromosome floor at what canonical train actually has.
    chrom_floor = min(MIN_CHROMOSOMES, int(pool["chromosome"].nunique())) if "chromosome" in pool else 0

    keep, seen = [], set()

    def take(idx) -> None:
        if idx not in seen and len(keep) < target_rows:
            seen.add(idx)
            keep.append(idx)

    if chrom_floor:
        for _, grp in shuffled.groupby("chromosome", sort=False):
            take(grp.index[0])
    if "label" in shuffled.columns:
        pos = shuffled[shuffled["label"] == 1].index
        neg = shuffled[shuffled["label"] == 0].index
        for idx in pos[: max(0, MIN_POSITIVES - sum(1 for i in keep if pool.loc[i, "label"] == 1))]:
            take(idx)
        for idx in neg[: max(0, MIN_NEGATIVES - sum(1 for i in keep if pool.loc[i, "label"] == 0))]:
            take(idx)
    for idx in shuffled.index:
        if len(keep) >= target_rows:
            break
        take(idx)

    curated = pool.loc[keep[:target_rows]].sort_index().reset_index(drop=True)

    assert len(curated) == target_rows, f"{len(curated)} != {target_rows}"
    n_pos = int((curated["label"] == 1).sum()) if "label" in curated else -1
    n_neg = int((curated["label"] == 0).sum()) if "label" in curated else -1
    n_chr = int(curated["chromosome"].nunique()) if "chromosome" in curated else -1
    assert n_pos < 0 or n_pos >= MIN_POSITIVES, n_pos
    assert n_neg < 0 or n_neg >= MIN_NEGATIVES, n_neg
    assert n_chr < 0 or n_chr >= chrom_floor, n_chr

    submission_path.mkdir(parents=True, exist_ok=True)
    # index=False: the package rejects a named index, and a written index would add a column.
    curated.to_parquet(submission_path / "curated.parquet", index=False)
    print(
        f"curate: kept {len(curated)}/{len(pool)} train variants "
        f"({n_pos} pos / {n_neg} neg, rate {n_pos / max(len(curated), 1):.4f}, {n_chr} chromosomes)"
    )


if __name__ == "__main__":
    main()
