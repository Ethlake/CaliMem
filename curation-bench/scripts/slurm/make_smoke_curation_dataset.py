#!/usr/bin/env python3
"""Build a tiny local curation dataset with self-consistent Arrow metadata."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from datasets import load_from_disk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--split-name", default="train")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise SystemExit(f"expected JSON object: {path}")
    return data


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def data_file_sizes(output_dir: Path, state: dict[str, Any]) -> tuple[list[int], int]:
    files = state.get("_data_files")
    if not isinstance(files, list) or not files:
        raise SystemExit(f"state.json has no _data_files entries: {output_dir / 'state.json'}")

    sizes: list[int] = []
    for entry in files:
        if not isinstance(entry, dict) or "filename" not in entry:
            raise SystemExit(f"invalid state.json data file entry: {entry!r}")
        path = output_dir / str(entry["filename"])
        if not path.is_file():
            raise SystemExit(f"state.json references missing data file: {path}")
        sizes.append(path.stat().st_size)
    return sizes, sum(sizes)


def repair_dataset_info(
    output_dir: Path,
    *,
    rows: int,
    split_name: str,
    dataset_name: str,
) -> dict[str, Any]:
    state = read_json(output_dir / "state.json")
    shard_sizes, dataset_size = data_file_sizes(output_dir, state)

    info_path = output_dir / "dataset_info.json"
    info = read_json(info_path)
    info["dataset_size"] = dataset_size
    info.pop("download_checksums", None)
    info.pop("download_size", None)
    info["splits"] = {
        split_name: {
            "name": split_name,
            "num_bytes": dataset_size,
            "num_examples": rows,
            "shard_lengths": [rows] if len(shard_sizes) == 1 else [],
            "dataset_name": dataset_name,
        }
    }
    write_json(info_path, info)
    return info


def validate_output(output_dir: Path, *, rows: int, split_name: str) -> None:
    ds = load_from_disk(str(output_dir))
    if len(ds) != rows:
        raise SystemExit(f"reloaded dataset has {len(ds)} rows, expected {rows}")

    info = read_json(output_dir / "dataset_info.json")
    split = info.get("splits", {}).get(split_name)
    if not isinstance(split, dict):
        raise SystemExit(f"dataset_info.json missing split {split_name!r}")
    if split.get("num_examples") != rows:
        raise SystemExit(
            "dataset_info.json num_examples mismatch: "
            f"{split.get('num_examples')} != {rows}"
        )
    shard_lengths = split.get("shard_lengths")
    if isinstance(shard_lengths, list) and shard_lengths and sum(shard_lengths) != rows:
        raise SystemExit(f"dataset_info.json shard_lengths mismatch: {shard_lengths}")
    data_file_sizes(output_dir, read_json(output_dir / "state.json"))


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if input_dir == output_dir:
        raise SystemExit("--input-dir and --output-dir must differ")
    if args.rows <= 0:
        raise SystemExit("--rows must be positive")
    if not input_dir.is_dir():
        raise SystemExit(f"missing input dataset: {input_dir}")
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"output exists, pass --overwrite to replace: {output_dir}")
        shutil.rmtree(output_dir)

    source = load_from_disk(str(input_dir))
    if args.rows > len(source):
        raise SystemExit(f"requested {args.rows} rows but source has only {len(source)}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    smoke = source.select(range(args.rows))
    smoke.save_to_disk(str(output_dir))

    dataset_name = args.dataset_name or output_dir.name
    info = repair_dataset_info(
        output_dir,
        rows=args.rows,
        split_name=args.split_name,
        dataset_name=dataset_name,
    )
    validate_output(output_dir, rows=args.rows, split_name=args.split_name)

    manifest = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "rows_available": len(source),
        "rows_written": args.rows,
        "split_name": args.split_name,
        "dataset_name": dataset_name,
        "dataset_size": info["dataset_size"],
    }
    manifest_path = output_dir.parent / f"{output_dir.name}.manifest.json"
    write_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
