#!/usr/bin/env python
"""Build nvidia/OpenCodeInstruct into an HF Arrow candidate pool for the code domain.

Source: ``nvidia/OpenCodeInstruct`` (~4.97M rows, single ``train`` split; schema
``{id, input, output, domain, generation_algorithm, llm_judgement, unit_tests,
tests_execution_status, average_test_score}`` — all stored as strings). We map
each row to the code domain's required ``messages`` column
(``user=input``, ``assistant=output``) and keep every other column as
provenance/quality metadata for the curation agent to filter on. The agent's
``curate.py`` then does ``load_from_disk(...).select(indices).save_to_disk(out)``.

The curation budget is small (1K), so the full 5M-row pool is unnecessary and
slow to scan. By default we cap the pool at ``--max-rows`` (a large but bounded
pool, comparable to the other setups' pools); pass ``--max-rows 0`` to build the
full 5M-row pool. ``--smoke-rows N`` builds a tiny CI/smoke pool.

Streaming is used whenever a finite cap is requested, so a smoke/bounded build
pulls only what it needs instead of materializing the full ~6.4 GB download.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path

from datasets import Dataset, load_dataset

# Repo root; override with DATA_AGENT_ROOT. Anchors the on-disk output default.
_REPO_ROOT = Path(os.environ.get("DATA_AGENT_ROOT") or Path(__file__).resolve().parents[2])

HF_DATASET = "nvidia/OpenCodeInstruct"
# `llm_judgement` joins the upstream scalar quality ratings (it is the other one
# alongside `average_test_score`). `unit_tests` / `tests_execution_status` stay
# out: content-level fields, which no other domain's pool exposes.
KEEP_PROVENANCE = [
    "id", "domain", "generation_algorithm", "average_test_score", "llm_judgement",
]

DEFAULT_OUT = _REPO_ROOT / "artifacts/curation-bench/local_data/opencode_instruct_arrow"
# Bounded default pool size (overkill for a 1K budget but a meaningful curation
# pool; comparable to the other setups). `--max-rows 0` builds the full 5M.
DEFAULT_MAX_ROWS = 500_000


def _to_row(ex: dict) -> dict:
    out = {
        "messages": [
            {"role": "user", "content": str(ex.get("input", ""))},
            {"role": "assistant", "content": str(ex.get("output", ""))},
        ]
    }
    for col in KEEP_PROVENANCE:
        out[col] = ex.get(col)
    return out


def _open(source: str, streaming: bool):
    """Open the pool from a local snapshot dir (data/train-*.parquet) or the Hub id."""
    local = Path(source)
    shards = sorted(str(q) for q in (local / "data").glob("train-*.parquet")) if local.is_dir() else []
    if shards:
        return load_dataset("parquet", data_files=shards, split="train", streaming=streaming)
    return load_dataset(source, split="train", streaming=streaming)


def build(out_dir: Path, max_rows: int, smoke_rows: int | None,
          source: str = HF_DATASET, num_proc: int | None = None) -> None:
    cap = smoke_rows if smoke_rows is not None else (max_rows if max_rows > 0 else None)

    if cap is not None:
        print(f"streaming {source} train, taking {cap} rows")
        stream = _open(source, streaming=True)
        if smoke_rows is not None:
            # span a couple of shards for variety (cheap take is fine for smoke).
            stream = stream.shuffle(seed=123, buffer_size=10_000)
        rows = [_to_row(ex) for ex in itertools.islice(stream, cap)]
        ds = Dataset.from_list(rows)
    else:
        print(f"loading FULL {source} train (~5M rows) — this is large")
        raw = _open(source, streaming=False)
        ds = raw.map(
            _to_row, remove_columns=raw.column_names, desc="to messages",
            num_proc=num_proc,
        )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))

    counts: dict[str, int] = {}
    for d in ds["domain"]:
        counts[str(d)] = counts.get(str(d), 0) + 1
    manifest = {
        "hf_dataset": HF_DATASET,
        "source": source,
        "total_rows": len(ds),
        "columns": ds.column_names,
        "max_rows": max_rows,
        "smoke_rows": smoke_rows,
        "rows_per_domain": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "chat_mapping": {"user": "input", "assistant": "output"},
    }
    manifest_path = out_dir.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {len(ds)} rows -> {out_dir}")
    print(f"manifest -> {manifest_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--max-rows", type=int, default=DEFAULT_MAX_ROWS,
        help="Cap the pool at N rows (0 = full 5M). Default 500k.",
    )
    ap.add_argument(
        "--smoke-rows", type=int, default=None,
        help="If set, build a tiny shuffled smoke pool of N rows instead.",
    )
    ap.add_argument(
        "--source", default=HF_DATASET,
        help="Local snapshot dir (with data/train-*.parquet) or a Hub id. "
             "Default: the Hub id (downloads).",
    )
    ap.add_argument("--num-proc", type=int, default=None, help="map() workers for the full build.")
    args = ap.parse_args()
    build(args.out, args.max_rows, args.smoke_rows, args.source, args.num_proc)


if __name__ == "__main__":
    main()
