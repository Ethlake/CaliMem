"""The only sanctioned way to read a benchmark dataset.

Everything downstream -- the runner, the validator, an agent's curation -- goes through here,
so the canonical files are opened one way and one way only.
"""
from __future__ import annotations

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
CONFIG = json.loads((PROJECT_ROOT / "configs" / "datasets.json").read_text(encoding="utf-8"))

#: dataset aliases, in registry order
DATASETS: list[str] = list(CONFIG["datasets"])

#: columns a curated artifact must carry through unchanged; `validate.py` enforces this
IMMUTABLE_COLUMNS = (
    "variant_id", "chromosome", "position", "ref", "alt", "sequence",
    "label", "effect_size", "consequence", "gc_content", "split",
)

#: length of the shipped sequence window, in base pairs
WINDOW_BP = int(CONFIG["window"]["total_bp"])
#: index of the variant base inside that window
VARIANT_INDEX = int(CONFIG["window"]["flank_bp"])


def path(name: str, data_dir: str | Path | None = None) -> Path:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return Path(data_dir or ROOT) / f"{name}.parquet"


@lru_cache(maxsize=8)
def _read_bytes(resolved: str) -> tuple[pd.DataFrame, str]:
    """Parse the parquet from the SAME bytes that were hashed.

    Hashing a path and then parsing that path are two separate reads of a file that can change in
    between. The recorded digest would then describe a file that was never scored -- exactly
    backwards for a provenance record, and undetectable afterwards. Reading once into memory and
    deriving BOTH the frame and the digest from those bytes makes `canonical_sha256` a statement
    about the data that was actually used, not about whatever is at that path when the run ends.
    """
    raw = Path(resolved).read_bytes()
    if raw[:40].startswith(b"version https://git-lfs.github.com/spec/"):
        nl = chr(10)
        raise SystemExit(
            f"{resolved} is a Git LFS POINTER, not the dataset." + nl
            + "This package stores data/*.parquet in Git LFS, so the clone fetched pointer files" + nl
            + "instead of content. That happens when git-lfs is not installed, when" + nl
            + "GIT_LFS_SKIP_SMUDGE=1 is set, or when the repo was downloaded as a zip from a web UI." + nl
            + "  fix:  git lfs install && git lfs pull" + nl
            + "Without it the file is a few hundred bytes of text and nothing downstream can work."
        )
    return pd.read_parquet(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()


def _read(resolved: str) -> pd.DataFrame:
    return _read_bytes(resolved)[0]


def dataset_digest(name: str, data_dir: str | Path | None = None) -> str:
    """sha256 of the exact bytes `load_dataset` parsed for this dataset."""
    return _read_bytes(str(path(name, data_dir)))[1]


def load_dataset(
    name: str, splits: str | list[str] | None = None, data_dir: str | Path | None = None
) -> pd.DataFrame:
    """Load a dataset, optionally restricted to one or more splits.

    Returns a COPY, so a caller mutating the frame cannot poison the cache for the next caller
    -- which matters here because a curation function's whole job is to mutate.

    Asserts the column contract on every call. The expensive per-row checks (reference base
    agreement, chromosome-disjointness of the splits) are NOT done here because this is called
    repeatedly inside a curation loop; run `python -m data.validate` for those.
    """
    file = path(name, data_dir)
    if not file.exists():
        raise FileNotFoundError(
            f"missing {file}; build it with "
            f"`python -m data.prepare_data --dataset {name} --genome /path/to/hg38.fa`"
        )
    frame = _read(str(file))
    if tuple(frame.columns) != tuple(IMMUTABLE_COLUMNS):
        raise ValueError(
            f"{file.name}: column set/order is not the frozen contract.\n"
            f"  expected: {list(IMMUTABLE_COLUMNS)}\n"
            f"  found   : {list(frame.columns)}"
        )
    if splits is not None:
        wanted = [splits] if isinstance(splits, str) else list(splits)
        unknown = set(wanted) - {"train", "val", "test"}
        if unknown:
            raise ValueError(f"unknown split(s) {sorted(unknown)}")
        frame = frame[frame["split"].isin(wanted)]
    return frame.copy()


def task_config(name: str) -> dict:
    """The frozen per-dataset configuration: evidence type, label definition, split scheme."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return dict(CONFIG["datasets"][name])


def reference_sequence(frame: pd.DataFrame) -> np.ndarray:
    """The REFERENCE-allele window for each row.

    Rows ship the alternate-allele window; the reference one is the same string with `ref` put
    back at the centre. Deriving it rather than storing it means the two alleles cannot drift
    apart, and it halves the size of the shipped file.
    """
    seqs = frame["sequence"].to_numpy(str)
    refs = frame["ref"].to_numpy(str)
    i = VARIANT_INDEX
    return np.array([s[:i] + r + s[i + 1:] for s, r in zip(seqs, refs)], dtype=object)
