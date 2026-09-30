#!/usr/bin/env python
"""Build the LESS 4-source instruction mixture into an HF Arrow candidate pool.

Source: the LESS/Tulu processed jsonl files (one per source) with schema
``{dataset, id, messages: [{role, content}, ...]}``. We concatenate the four
sources into a single HF ``Dataset`` saved with ``save_to_disk`` so the text
curation domain can treat it exactly like the VLM Arrow pools: the agent's
``curate.py`` does ``load_from_disk(...).select(indices).save_to_disk(out)``.

The candidate pool keeps three columns — ``messages`` (the curated/trained
content + the required-column the text domain validates), plus ``dataset`` and
``id`` for provenance/dedup. No flattening: ``messages`` stays a list of
``{role, content}`` structs.

Default source/output paths match the 2026-06-18 multi-domain provisioning.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import Dataset

# Repo root; override with DATA_AGENT_ROOT. Anchors the on-disk output default.
_REPO_ROOT = Path(os.environ.get("DATA_AGENT_ROOT") or Path(__file__).resolve().parents[2])

# LESS processed jsonl, one file per source. External GREATS data — provision it
# yourself and point --source-root / LESS_SOURCE_ROOT at it. Default is a
# repo-local placeholder.
DEFAULT_SOURCE_ROOT = Path(
    os.environ.get("LESS_SOURCE_ROOT")
    or _REPO_ROOT / "artifacts/curation-bench/local_data/less_source/train/processed"
)
SOURCES = {
    "flan_v2": "flan_v2/flan_v2_data.jsonl",
    "cot": "cot/cot_data.jsonl",
    "dolly": "dolly/dolly_data.jsonl",
    "oasst1": "oasst1/oasst1_data.jsonl",
}
DEFAULT_OUT = _REPO_ROOT / "artifacts/curation-bench/local_data/lessmix_arrow"


def _load_source(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rows.append(
                {
                    "dataset": rec["dataset"],
                    "id": rec["id"],
                    "messages": rec["messages"],
                }
            )
    return rows


def build(source_root: Path, out_dir: Path, smoke_per_source: int | None) -> None:
    all_rows: list[dict] = []
    counts: dict[str, int] = {}
    for name, rel in SOURCES.items():
        src = source_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"missing LESS source jsonl: {src}")
        rows = _load_source(src)
        if smoke_per_source is not None:
            rows = rows[:smoke_per_source]
        counts[name] = len(rows)
        all_rows.extend(rows)
        print(f"  {name}: {len(rows)} rows")

    ds = Dataset.from_list(all_rows)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))

    manifest = {
        "source_root": str(source_root),
        "sources": SOURCES,
        "rows_per_source": counts,
        "total_rows": len(all_rows),
        "columns": ds.column_names,
        "smoke_per_source": smoke_per_source,
    }
    manifest_path = out_dir.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved {len(all_rows)} rows -> {out_dir}")
    print(f"manifest -> {manifest_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--smoke-per-source",
        type=int,
        default=None,
        help="If set, take only the first N rows of each source (CI smoke pool).",
    )
    args = ap.parse_args()
    build(args.source_root, args.out, args.smoke_per_source)


if __name__ == "__main__":
    main()
