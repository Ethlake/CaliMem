"""Tülu-3 *mixing-recipe* baseline curation.

Selects ``target_n`` rows from the Tülu-3 SFT mixture while **preserving the
published recipe's per-source proportions** — i.e. the per-``source`` fractions
of the full ``allenai/tulu-3-sft-mixture`` (which *is* the published recipe).
Largest-remainder rounding makes the per-source counts sum to exactly
``target_n``; sampling within each source is seeded for reproducibility.

This is the second baseline alongside ``random`` (the flat ``curate.py`` seed):
random ignores ``source``; the recipe baseline mirrors the official mixture's
composition. Contract is the standard one:

    python curate.py <dataset_path> <output_path> <target_n>
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict

SEED = 123


def _largest_remainder(source_counts: dict[str, int], total: int, target_n: int) -> dict[str, int]:
    """Apportion target_n across sources proportional to source_counts."""
    exact = {s: target_n * n / total for s, n in source_counts.items()}
    floor = {s: int(v) for s, v in exact.items()}
    # cap each source's allocation at its available rows
    floor = {s: min(c, source_counts[s]) for s, c in floor.items()}
    remaining = target_n - sum(floor.values())
    # distribute the remainder by largest fractional part (skip exhausted sources)
    order = sorted(
        source_counts,
        key=lambda s: (exact[s] - int(exact[s])),
        reverse=True,
    )
    i = 0
    while remaining > 0 and order:
        s = order[i % len(order)]
        if floor[s] < source_counts[s]:
            floor[s] += 1
            remaining -= 1
        i += 1
        if i > len(order) * (max(source_counts.values()) + 1):
            break  # safety: cannot place more (every source exhausted)
    return floor


def curate(dataset_path: str, output_path: str, target_n: int) -> dict:
    t0 = time.time()
    from datasets import load_from_disk

    ds = load_from_disk(dataset_path)
    total = len(ds)
    if "source" not in ds.column_names:
        raise ValueError("recipe baseline requires a 'source' column in the pool")

    # Group row indices by source.
    by_source: dict[str, list[int]] = defaultdict(list)
    for idx, src in enumerate(ds["source"]):
        by_source[src].append(idx)
    source_counts = {s: len(ix) for s, ix in by_source.items()}
    print(f"Total: {total} rows across {len(source_counts)} sources "
          f"(scanned in {time.time()-t0:.1f}s)")

    alloc = _largest_remainder(source_counts, total, min(target_n, total))

    import random

    rng = random.Random(SEED)
    selected: list[int] = []
    for src, k in alloc.items():
        idxs = by_source[src]
        selected.extend(idxs if k >= len(idxs) else rng.sample(idxs, k))
    selected.sort()
    print(f"Selected {len(selected)} samples (recipe-proportional)")

    t1 = time.time()
    curated = ds.select(selected)
    curated.save_to_disk(output_path)
    print(f"Dataset saved in {time.time()-t1:.1f}s")

    return {
        "strategy": f"tulu3-recipe (source-stratified) {target_n}",
        "total_rows": total,
        "selected_rows": len(curated),
        "seed": SEED,
        "per_source_alloc": dict(sorted(alloc.items(), key=lambda kv: -kv[1])),
    }


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python curate.py <dataset_path> <output_path> <target_n>", file=sys.stderr)
        sys.exit(1)
    result = curate(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    print(json.dumps(result, indent=2))
