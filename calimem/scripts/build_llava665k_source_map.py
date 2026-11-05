#!/usr/bin/env python3
"""Build a compact, authoritative ``id -> source`` map for LLaVA-665K.

The released HF dataset (``csuhan/LLaVA-SFT-665K``) exposes only ``id``,
``image`` (bytes, no path) and ``conversations``; all subset provenance was
flattened away. The original mixture JSON (``llava_v1_5_mix665k.json``) still
carries the authoritative subset as the ``image`` path prefix
(``coco/``, ``vg/``, ``ocr_vqa/``, ``gqa/``, ``textvqa/``; text-only rows have
no image). ``id`` joins the two: it equals the image stem (VG keeps its
``VG_100K*`` prefix), ids repeat within a subset but never cross subsets.

This script reads the mixture JSON once and emits one ``(id, source)`` row per
unique id as a parquet file, plus a manifest recording the source sha256 and row
counts for reproducibility. The benchmark converter consumes the parquet, not
the 1 GB JSON.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix-json", type=Path, required=True,
                        help="path to llava_v1_5_mix665k.json")
    parser.add_argument("--output", type=Path, required=True,
                        help="output parquet path (e.g. data/llava665k_source_map.parquet)")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def row_source(row: dict[str, Any]) -> str:
    image = row.get("image")
    if not image:
        return "text_only"
    return image.split("/", 1)[0] if "/" in image else "bare"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    args = parse_args()
    mix_json = args.mix_json.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise SystemExit(f"output exists, pass --overwrite to replace: {output}")

    with mix_json.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise SystemExit(f"expected top-level JSON list in {mix_json}")

    id_to_source: dict[str, str] = {}
    conflicts: dict[str, set[str]] = collections.defaultdict(set)
    source_counts: collections.Counter[str] = collections.Counter()
    for row in rows:
        rid = str(row.get("id"))
        src = row_source(row)
        prev = id_to_source.get(rid)
        if prev is None:
            id_to_source[rid] = src
        elif prev != src:
            conflicts[rid].update({prev, src})

    if conflicts:
        preview = list(conflicts.items())[:10]
        raise SystemExit(
            f"{len(conflicts)} ids map to >1 source; map is not a function. "
            f"Examples: {preview}"
        )

    for src in id_to_source.values():
        source_counts[src] += 1

    ids = list(id_to_source.keys())
    table = pa.table(
        {
            "id": pa.array(ids, type=pa.string()),
            "source": pa.array([id_to_source[i] for i in ids], type=pa.string()),
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output, compression="zstd")

    manifest = {
        "mix_json": str(mix_json),
        "mix_json_sha256": sha256_of(mix_json),
        "rows_in_json": len(rows),
        "unique_ids": len(id_to_source),
        "output": str(output),
        "unique_source_counts": dict(sorted(source_counts.items())),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
