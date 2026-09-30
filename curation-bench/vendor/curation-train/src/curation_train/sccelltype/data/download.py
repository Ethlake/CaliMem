#!/usr/bin/env python
"""Install every publisher source this benchmark builds from.

Selected Abdelaal et al. members are fetched without downloading the 3.7 GB
ZIP: the Zenodo object supports HTTP byte ranges, so this module reads the ZIP
central directory, downloads only the requested compressed members, and
verifies each member's uncompressed size and CRC32 before atomically
installing it.  The mtANN bundle and the scIB pancreas atlas are plain objects
and are streamed whole against their published digests.
"""
from __future__ import annotations

import argparse
import binascii
import hashlib
import io
import os
from pathlib import Path
import struct
import time
import urllib.request
import zipfile
import zlib


ARCHIVE_URL = (
    "https://zenodo.org/api/records/3357167/files/"
    "scRNAseq_Benchmark_datasets.zip/content"
)
ARCHIVE_SIZE = 3_671_466_589
ARCHIVE_MD5 = "b799a660b8bcaf5f3580a9b6f9372e5b"

# mtANN's compact, redistributable benchmark bundle.  This is used only for
# the multi-protocol PBMC task; the other three tasks retain the original
# Abdelaal benchmark files below.
COMPACT_ARCHIVE_URL = "https://zenodo.org/api/records/7922657/files/datasets.zip/content"
COMPACT_ARCHIVE_SIZE = 107_404_375
COMPACT_ARCHIVE_MD5 = "426a7db527dd52a0e785e09f689f2ebf"
COMPACT_RECORD_URL = "https://zenodo.org/records/7922657"
PBMC_PROTOCOL_KEYS = ("v2", "v3", "id", "dr", "sw")

# The scIB human pancreas atlas.  Figshare serves a single plain .h5ad, so this
# one is fetched whole rather than through the ZIP range reader.  Both digests
# the record publishes are checked; a size-only check cannot see a truncated
# retry that happens to land on a block boundary.
PANCREAS_ATLAS_URL = "https://ndownloader.figshare.com/files/24539828"
PANCREAS_ATLAS_RECORD_URL = "https://doi.org/10.6084/m9.figshare.12420968.v8"
PANCREAS_ATLAS_SIZE = 315_955_785
PANCREAS_ATLAS_MD5 = "5aa155652b998c90395a0c9bd731b4b3"
PANCREAS_ATLAS_SHA256 = (
    "97e6dfd65553e4d10aa3ef5d904362970a75c677c31d70fabc9234191a09db8c"
)
PANCREAS_ATLAS_FILENAME = "human_pancreas_norm_complexBatch.h5ad"

MEMBER_GROUPS = {
    "pbmc_open_set": (
        "Rejection/Unseen populations/Rejection_data.csv",
        "Rejection/Unseen populations/Rejection_Labels.csv",
        "Rejection/Unseen populations/Rejection_folds.RData",
        "Rejection/Unseen populations/Statistics.xlsx",
        "Rejection/Unseen populations/ReadME.txt",
    ),
}


def _request(url: str, *, byte_range: tuple[int, int] | None = None, retries: int = 8) -> bytes:
    headers = {"User-Agent": "biotask-celltype/1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
                payload = response.read()
            if byte_range is not None:
                expected = byte_range[1] - byte_range[0] + 1
                if len(payload) != expected:
                    raise IOError(f"range returned {len(payload):,} bytes; expected {expected:,}")
            return payload
        except Exception as exc:  # network retries are deterministic and bounded
            last = exc
            if attempt + 1 == retries:
                break
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"download failed after {retries} attempts: {last}")


class RemoteZip:
    """Minimal read-only ZIP reader for ordinary (non-ZIP64) remote archives."""

    _CENTRAL = struct.Struct("<4s6H3L5H2L")
    _LOCAL = struct.Struct("<4s5H3L2H")
    _EOCD = struct.Struct("<4s4H2LH")

    def __init__(self, url: str, size: int):
        self.url = url
        self.size = int(size)
        self.members = self._read_directory()

    def _read_directory(self) -> dict[str, dict[str, int]]:
        tail_size = min(self.size, 65_557)
        tail_start = self.size - tail_size
        tail = _request(self.url, byte_range=(tail_start, self.size - 1))
        marker = bytes.fromhex("504b0506")
        eocd_at = tail.rfind(marker)
        if eocd_at < 0:
            raise ValueError("ZIP end-of-central-directory record not found")
        eocd = self._EOCD.unpack_from(tail, eocd_at)
        entries, directory_size, directory_at = eocd[4], eocd[5], eocd[6]
        if directory_at >= tail_start and directory_at + directory_size <= self.size:
            directory = tail[directory_at - tail_start : directory_at - tail_start + directory_size]
        else:
            directory = _request(
                self.url,
                byte_range=(directory_at, directory_at + directory_size - 1),
            )

        out: dict[str, dict[str, int]] = {}
        cursor = 0
        central_marker = bytes.fromhex("504b0102")
        for _ in range(entries):
            row = self._CENTRAL.unpack_from(directory, cursor)
            if row[0] != central_marker:
                raise ValueError(f"invalid central-directory entry at byte {cursor}")
            name_len, extra_len, comment_len = row[10], row[11], row[12]
            name = directory[cursor + 46 : cursor + 46 + name_len].decode("utf-8")
            out[name] = {
                "method": row[4],
                "crc32": row[7],
                "compressed_size": row[8],
                "size": row[9],
                "local_offset": row[16],
            }
            cursor += 46 + name_len + extra_len + comment_len
        return out

    def read(self, name: str) -> bytes:
        info = self.members[name]
        offset = info["local_offset"]
        header = _request(self.url, byte_range=(offset, offset + self._LOCAL.size - 1))
        row = self._LOCAL.unpack(header)
        if row[0] != bytes.fromhex("504b0304"):
            raise ValueError(f"invalid local header for {name}")
        name_len, extra_len = row[9], row[10]
        payload_at = offset + self._LOCAL.size + name_len + extra_len
        compressed = _request(
            self.url,
            byte_range=(payload_at, payload_at + info["compressed_size"] - 1),
        )
        if info["method"] == 0:
            raw = compressed
        elif info["method"] == 8:
            raw = zlib.decompress(compressed, -zlib.MAX_WBITS)
        else:
            raise ValueError(f"unsupported ZIP compression method {info['method']} for {name}")
        if len(raw) != info["size"]:
            raise IOError(f"size mismatch for {name}: {len(raw)} != {info['size']}")
        crc = binascii.crc32(raw) & 0xFFFFFFFF
        if crc != info["crc32"]:
            raise IOError(f"CRC32 mismatch for {name}: {crc:08x} != {info['crc32']:08x}")
        return raw

    def extract(self, name: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        payload = self.read(name)
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
        return destination


def download(groups: list[str], destination: Path, *, force: bool = False) -> list[Path]:
    archive = RemoteZip(ARCHIVE_URL, ARCHIVE_SIZE)
    written: list[Path] = []
    for group in groups:
        for member in MEMBER_GROUPS[group]:
            target = destination / group / Path(member).name
            expected = archive.members[member]["size"]
            expected_crc = archive.members[member]["crc32"]
            if (
                target.exists()
                and target.stat().st_size == expected
                and _crc32(target) == expected_crc
                and not force
            ):
                print(f"[keep] verified CRC32 {target} ({expected:,} bytes)")
            else:
                print(f"[download] {member} -> {target}")
                archive.extract(member, target)
                print(f"[verified] CRC32 + size ({expected:,} bytes)")
            written.append(target)
    return written


def _md5(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # nosec B324 - required to verify the publisher's checksum
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _crc32(path: Path, block_size: int = 8 * 1024 * 1024) -> int:
    checksum = 0
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            checksum = binascii.crc32(block, checksum)
    return checksum & 0xFFFFFFFF


def _download_verified(
    url: str,
    path: Path,
    *,
    size: int,
    md5: str,
    sha256: str | None = None,
    force: bool = False,
) -> Path:
    """Download one object atomically and verify every published digest.

    A pre-existing file is never trusted by name alone: its size and checksums
    are recomputed before reuse.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        if (
            path.stat().st_size == size
            and _md5(path) == md5
            and (sha256 is None or _sha256(path) == sha256)
        ):
            print(f"[keep] verified {path}")
            return path
        raise IOError(
            f"existing file failed size/checksum validation: {path}; "
            "pass --force to replace it"
        )

    temporary = path.with_suffix(path.suffix + ".part")
    if temporary.exists():
        temporary.unlink()
    print(f"[download] {url} -> {path}")
    request = urllib.request.Request(url, headers={"User-Agent": "biotask-celltype/1.0"})
    md5_digest = hashlib.md5()  # nosec B324 - the publisher's record specifies MD5
    sha256_digest = hashlib.sha256()
    observed = 0
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            while block := response.read(8 * 1024 * 1024):
                handle.write(block)
                md5_digest.update(block)
                sha256_digest.update(block)
                observed += len(block)
            handle.flush()
            os.fsync(handle.fileno())
        if observed != size:
            raise IOError(f"downloaded {observed:,} bytes; expected {size:,}")
        if md5_digest.hexdigest() != md5:
            raise IOError(f"MD5 mismatch: {md5_digest.hexdigest()} != {md5}")
        if sha256 is not None and sha256_digest.hexdigest() != sha256:
            raise IOError(f"SHA-256 mismatch: {sha256_digest.hexdigest()} != {sha256}")
        temporary.replace(path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    print(f"[verified] MD5 {md5} ({observed:,} bytes)")
    return path


def download_compact_archive(path: Path, *, force: bool = False) -> Path:
    """Download and verify the mtANN compact bundle atomically."""

    return _download_verified(
        COMPACT_ARCHIVE_URL,
        path,
        size=COMPACT_ARCHIVE_SIZE,
        md5=COMPACT_ARCHIVE_MD5,
        force=force,
    )


def download_pancreas_atlas(destination: Path, *, force: bool = False) -> Path:
    """Install the scIB human pancreas atlas used by ``pancreas_crosstech``."""

    return _download_verified(
        PANCREAS_ATLAS_URL,
        destination / "pancreas" / PANCREAS_ATLAS_FILENAME,
        size=PANCREAS_ATLAS_SIZE,
        md5=PANCREAS_ATLAS_MD5,
        sha256=PANCREAS_ATLAS_SHA256,
        force=force,
    )


def extract_pbmc_protocols(
    archive_path: Path,
    destination: Path,
    *,
    force: bool = False,
) -> list[Path]:
    """Extract only the five raw-count PBMC protocols needed by the task.

    ``datasets/pbmc.zip`` is itself nested in the outer archive.  The matrix
    files remain as one-member ``.csv.zip`` files so extraction is compact and
    pandas can stream/decompress them directly during harmonization.
    """

    if archive_path.stat().st_size != COMPACT_ARCHIVE_SIZE or _md5(archive_path) != COMPACT_ARCHIVE_MD5:
        raise IOError(f"compact archive failed Zenodo size/checksum verification: {archive_path}")
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(archive_path) as outer:
        pbmc_bytes = outer.read("datasets/pbmc.zip")
    with zipfile.ZipFile(io.BytesIO(pbmc_bytes)) as inner:
        members = set(inner.namelist())
        for key in PBMC_PROTOCOL_KEYS:
            for member in (f"pbmc/{key}.csv.zip", f"pbmc/{key}_label.csv"):
                if member not in members:
                    raise KeyError(f"missing expected nested member {member}")
                target = destination / Path(member).name
                info = inner.getinfo(member)
                if (
                    target.exists()
                    and target.stat().st_size == info.file_size
                    and _crc32(target) == info.CRC
                    and not force
                ):
                    print(f"[keep] verified CRC32 {target} ({info.file_size:,} bytes)")
                else:
                    temporary = target.with_suffix(target.suffix + ".part")
                    payload = inner.read(member)
                    crc = binascii.crc32(payload) & 0xFFFFFFFF
                    if len(payload) != info.file_size or crc != info.CRC:
                        raise IOError(f"nested ZIP validation failed for {member}")
                    with temporary.open("wb") as handle:
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
                    temporary.replace(target)
                    print(f"[extract] {member} -> {target}")
                written.append(target)
    return written


def download_pbmc_crossprotocol(
    destination: Path,
    *,
    archive_path: Path,
    force: bool = False,
) -> list[Path]:
    archive_path = download_compact_archive(archive_path, force=force)
    return extract_pbmc_protocols(archive_path, destination / "pbmc_crossprotocol", force=force)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("all", *MEMBER_GROUPS, "pancreas", "pbmc_crossprotocol"),
        default="all",
    )
    parser.add_argument("--destination", type=Path, default=Path(__file__).parent / "source")
    parser.add_argument(
        "--compact-archive",
        type=Path,
        default=Path(__file__).resolve().parents[2] / ".downloads" / "annotation_datasets_7922657.zip",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    groups = (
        list(MEMBER_GROUPS)
        if args.dataset == "all"
        else [args.dataset] if args.dataset in MEMBER_GROUPS else []
    )
    if groups:
        download(groups, args.destination, force=args.force)
    if args.dataset in {"all", "pancreas"}:
        download_pancreas_atlas(args.destination, force=args.force)
    if args.dataset in {"all", "pbmc_crossprotocol"}:
        download_pbmc_crossprotocol(
            args.destination,
            archive_path=args.compact_archive,
            force=args.force,
        )


if __name__ == "__main__":
    main()
