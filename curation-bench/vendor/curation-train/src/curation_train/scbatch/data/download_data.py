"""Download and checksum-verify immutable scIB source H5AD files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def verify(path: Path, record: dict) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    actual_size = path.stat().st_size
    if actual_size != record["size_bytes"]:
        raise ValueError(f"{path.name}: size {actual_size}, expected {record['size_bytes']}")
    for algorithm in ("md5", "sha256"):
        if algorithm not in record:            # harmonized files record sha256 only
            continue
        actual = digest(path, algorithm)
        if actual != record[algorithm]:
            raise ValueError(f"{path.name}: {algorithm} {actual}, expected {record[algorithm]}")


def download_one(alias: str, record: dict, destination: Path, force: bool = False) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / record["filename"]
    if target.exists() and not force:
        verify(target, record)
        print(f"[verified] {alias}: {target}")
        return target
    partial = target.with_suffix(target.suffix + ".part")
    request = Request(record["url"], headers={"User-Agent": "sc-batch-integration-benchmark/1.0"})
    with urlopen(request) as response, partial.open("wb") as handle:
        while chunk := response.read(8 * 1024 * 1024):
            handle.write(chunk)
    verify(partial, record)
    os.replace(partial, target)
    print(f"[downloaded] {alias}: {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help="pancreas, lung, immune (default: all)")
    parser.add_argument("--force", action="store_true", help="replace an existing source file")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--scope",
        choices=("canonical", "source", "all"),
        default="canonical",
        help="what --verify-only checks. 'canonical' (default) verifies the released "
             "data/*.h5ad against manifest['harmonized_files']; 'source' verifies the "
             "build-only publisher downloads under data/source/, which are NOT part of the "
             "release; 'all' verifies both.",
    )
    args = parser.parse_args()
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    names = args.datasets or list(manifest["files"])
    unknown = set(names) - set(manifest["files"])
    if unknown:
        parser.error(f"unknown datasets: {sorted(unknown)}")
    if not args.verify_only:
        for name in names:
            download_one(name, manifest["files"][name], HERE / "source", force=args.force)
        return
    # A release user has the canonical h5ads but not data/source/, so verifying sources by
    # default would fail for everyone who did not rebuild.
    if args.scope in ("canonical", "all"):
        for name in names:
            record = manifest["harmonized_files"][name]
            target = HERE / record["filename"]
            verify(target, record)
            print(f"[verified canonical] {name}: {target}")
    if args.scope in ("source", "all"):
        for name in names:
            record = manifest["files"][name]
            target = HERE / "source" / record["filename"]
            verify(target, record)
            print(f"[verified source] {name}: {target}")


if __name__ == "__main__":
    main()
