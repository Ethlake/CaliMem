#!/usr/bin/env python
"""Build the Tülu-3 SFT mixture into an HF Arrow candidate pool for the text domain.

Source: ``allenai/tulu-3-sft-mixture`` parquet shards (schema
``{id: str, messages: list<{content, role}>, source: str}``). We load the
shards, keep the three columns, and ``save_to_disk`` so the text curation domain
treats it exactly like the LESS pool: the agent's ``curate.py`` does
``load_from_disk(...).select(indices).save_to_disk(out)``.

``source`` is retained both for provenance and because the **Tülu-3 mixing
recipe** baseline (``curation/text/tulu3_recipe/curate.py``) samples in
proportion to the per-``source`` counts of the full mixture (the published
recipe).

Default source/output paths match the 2026-06-19 Tülu-3 bring-up.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import load_dataset

# Repo root; override with DATA_AGENT_ROOT. Anchors the on-disk path defaults.
_REPO_ROOT = Path(os.environ.get("DATA_AGENT_ROOT") or Path(__file__).resolve().parents[2])

DEFAULT_SRC = _REPO_ROOT / "artifacts/curation-bench/local_data/hf_datasets_cache/tulu-3-sft-mixture/data"
DEFAULT_OUT = _REPO_ROOT / "artifacts/curation-bench/local_data/tulu3_sft_arrow"
KEEP_COLUMNS = ["messages", "id", "source"]


def build(src_dir: Path, out_dir: Path, smoke_rows: int | None) -> None:
    files = sorted(str(p) for p in src_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet shards under {src_dir}")
    print(f"loading {len(files)} parquet shard(s) from {src_dir}")
    ds = load_dataset("parquet", data_files=files, split="train")

    drop = [c for c in ds.column_names if c not in KEEP_COLUMNS]
    if drop:
        ds = ds.remove_columns(drop)

    if smoke_rows is not None:
        # Deterministic stratified-ish smoke: shuffle (fixed seed) then take N so
        # the smoke pool spans multiple sources rather than one shard's source.
        ds = ds.shuffle(seed=123).select(range(min(smoke_rows, len(ds))))

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))

    # Per-source counts (the published-recipe proportions, for the recipe baseline).
    counts: dict[str, int] = {}
    for s in ds["source"]:
        counts[s] = counts.get(s, 0) + 1

    manifest = {
        "hf_dataset": "allenai/tulu-3-sft-mixture",
        "source_dir": str(src_dir),
        "total_rows": len(ds),
        "columns": ds.column_names,
        "smoke_rows": smoke_rows,
        "rows_per_source": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
    }
    manifest_path = out_dir.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {len(ds)} rows -> {out_dir}")
    print(f"manifest ({len(counts)} sources) -> {manifest_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--smoke-rows",
        type=int,
        default=None,
        help="If set, shuffle (seed 123) and keep only N rows (CI smoke pool).",
    )
    args = ap.parse_args()
    build(args.src, args.out, args.smoke_rows)


if __name__ == "__main__":
    main()
