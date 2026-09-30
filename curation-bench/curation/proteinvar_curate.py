#!/usr/bin/env python
"""proteinvar seed curation — a RANDOM, floor-safe subset of exactly target_rows TRAIN variants.

    python curate.py <dataset_path> <submission_path> <target_rows>

<dataset_path> is the train-only pool dir (one <dataset>.parquet). Writes
<submission_path>/curated.parquet.

The action space in this domain is ONE axis: which training rows to keep. Rows may only be
DROPPED — every value, column, dtype and the column order are immutable, and there is no
feature mask. Two independent budgets must both be satisfied:

  * curation-bench: EXACTLY target_rows rows (submit rejects anything else)
  * the package's own curated-artifact floors (data/validate.py), which for this domain are
    >=25%% of canonical train, >=30 distinct positions, >=10 distinct substituted amino
    acids, and non-zero DMS_score variance.

A uniform random draw of half the pool satisfies the package floors comfortably on the
shipped datasets, but this seed still REPAIRS the draw rather than trusting it: it seeds the
subset with one variant per position and one per substituted amino acid, then fills the rest
at random. That makes the baseline reproducible and floor-safe by construction.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0
MIN_POSITIONS = 30
MIN_DISTINCT_MUT_AA = 10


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
    order = rng.permutation(len(pool))
    shuffled = pool.iloc[order]

    # Anchor the floors first: one row per position, one per substituted amino acid.
    keep = []
    seen_idx = set()
    for col, floor in (("position", MIN_POSITIONS), ("mut_aa", MIN_DISTINCT_MUT_AA)):
        if col not in shuffled.columns:
            continue
        for _, grp in shuffled.groupby(col, sort=False):
            i = grp.index[0]
            if i not in seen_idx:
                seen_idx.add(i)
                keep.append(i)
            if len(seen_idx) >= target_rows:
                break
    # Fill the remainder at random.
    for i in shuffled.index:
        if len(keep) >= target_rows:
            break
        if i not in seen_idx:
            seen_idx.add(i)
            keep.append(i)

    curated = pool.loc[keep[:target_rows]]
    # Restore canonical row order so the artifact is deterministic; the runner re-sorts by
    # variant_id anyway, but a stable order makes diffs between iterations readable.
    curated = curated.sort_index().reset_index(drop=True)

    assert len(curated) == target_rows, f"{len(curated)} != {target_rows}"
    if "position" in curated.columns:
        assert curated["position"].nunique() >= MIN_POSITIONS
    if "mut_aa" in curated.columns:
        assert curated["mut_aa"].nunique() >= MIN_DISTINCT_MUT_AA
    if "DMS_score" in curated.columns:
        assert float(curated["DMS_score"].std(ddof=1)) > 0.0

    submission_path.mkdir(parents=True, exist_ok=True)
    # index=False: the package rejects a named index, and a written index would add a column.
    curated.to_parquet(submission_path / "curated.parquet", index=False)
    print(
        f"curate: kept {len(curated)}/{len(pool)} train variants "
        f"({curated['position'].nunique() if 'position' in curated else '?'} positions, "
        f"{curated['mut_aa'].nunique() if 'mut_aa' in curated else '?'} mut_aa)"
    )


if __name__ == "__main__":
    main()
