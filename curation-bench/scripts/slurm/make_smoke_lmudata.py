#!/usr/bin/env python3
"""Create tiny LMUData TSVs for benchmark smoke tests."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

# LMUData TSVs carry inline base64 images that exceed the default csv field cap.
csv.field_size_limit(sys.maxsize)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", default=["MMVet"])
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def copy_tsv_head(source: Path, dest: Path, rows: int) -> None:
    with source.open("r", encoding="utf-8", newline="") as in_handle, dest.open(
        "w", encoding="utf-8", newline=""
    ) as out_handle:
        reader = csv.reader(in_handle, delimiter="\t")
        writer = csv.writer(out_handle, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        header = next(reader)
        writer.writerow(header)
        for index, row in enumerate(reader):
            if index >= rows:
                break
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"output exists, pass --overwrite to replace: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for benchmark in args.benchmarks:
        source = source_dir / f"{benchmark}.tsv"
        if not source.exists():
            raise SystemExit(f"missing source TSV: {source}")
        copy_tsv_head(source, output_dir / source.name, rows=args.rows)
    print(f"smoke LMUData ready: {output_dir}")


if __name__ == "__main__":
    main()
