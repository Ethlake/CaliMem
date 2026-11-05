#!/usr/bin/env python
"""Verify every file listed in data/MANIFEST.sha256."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "MANIFEST.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


SOURCE_PREFIX = "data/source/"
SCOPES = ("all", "canonical", "source")


def verify(
    manifest: Path = DEFAULT_MANIFEST,
    root: Path = ROOT,
    *,
    scope: str = "all",
) -> list[Path]:
    """Verify manifest entries, optionally restricted to one scope.

    Publisher downloads are not part of the release, so a checkout without
    ``data/source/`` must still be able to verify what it does ship:
    ``scope="canonical"`` covers exactly the generated artifacts.
    """

    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    checked = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, relative = line.split(maxsplit=1)
        relative = relative.strip()
        is_source = relative.replace("\\", "/").startswith(SOURCE_PREFIX)
        if scope == "canonical" and is_source:
            continue
        if scope == "source" and not is_source:
            continue
        path = root / relative
        if not path.exists():
            raise FileNotFoundError(path)
        observed = sha256(path)
        if observed != expected:
            raise IOError(f"SHA-256 mismatch for {path}: {observed} != {expected}")
        checked.append(path)
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--scope",
        choices=SCOPES,
        default="all",
        help="'canonical' skips the publisher downloads, which are not released",
    )
    args = parser.parse_args()
    checked = verify(args.manifest, args.root, scope=args.scope)
    print(f"[verified] {len(checked)} {args.scope} files from {args.manifest}")


if __name__ == "__main__":
    main()
