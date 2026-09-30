"""The only sanctioned way to read a benchmark dataset.

Everything downstream -- the runner, the validator, the curation template -- goes through
here, so the canonical files are opened one way and one way only.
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
    "variant_id", "mutant", "wt_aa", "position", "mut_aa", "mutated_sequence",
    "DMS_score", "DMS_score_bin", "split",
    "fold_random_5", "fold_modulo_5", "fold_contiguous_5",
)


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

    Returns a COPY, so a caller mutating the frame cannot poison the cache for the next
    caller -- which matters here because a curation function's whole job is to mutate.
    """
    file = path(name, data_dir)
    if not file.exists():
        raise FileNotFoundError(
            f"missing {file}; build it with `python -m data.prepare_data --dataset {name}`"
        )
    frame = _read(str(file))
    # Cheap schema assertion on EVERY load. This is the contract downstream code relies on --
    # models index these columns by name and the validators compare against this exact tuple --
    # so a file with a renamed or reordered column must fail here rather than three layers
    # later with a confusing error. The expensive per-row checks (mutant/sequence agreement,
    # position-disjointness of the splits) are NOT done here because they are O(n) on every
    # call; run `python -m data.validate` for those.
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
    """The frozen per-dataset configuration: modality, split scheme, provenance, baseline."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return dict(CONFIG["datasets"][name])


def target_sequence(name: str, data_dir: str | Path | None = None) -> str:
    """Wild-type sequence, reconstructed from the variants rather than stored separately.

    Every row carries the full mutated sequence and the single substitution that produced it,
    so the wild type is recoverable by reverting one position. Doing it this way means there is
    no second copy of the sequence that could drift out of sync with the data.

    Reconstructing from one row and trusting it would defeat the point, so the result is
    checked against **every** row: each row's `wt_aa` must be the residue the reconstruction
    carries at that row's position, and every mutated sequence must have the same length. That
    catches a row belonging to a different protein, an off-by-one in the position index, and a
    mis-joined assay -- the failures that would otherwise surface as a quietly wrong feature
    matrix. (`data/validate.py` additionally checks the complementary direction, that
    `mutated_sequence[position-1] == mut_aa`, on every row.)
    """
    frame = load_dataset(name, data_dir=data_dir)
    row = frame.iloc[0]
    sequence = list(str(row["mutated_sequence"]))
    sequence[int(row["position"]) - 1] = str(row["wt_aa"])
    wildtype = "".join(sequence)

    lengths = frame["mutated_sequence"].str.len().unique()
    if len(lengths) != 1 or int(lengths[0]) != len(wildtype):
        raise ValueError(
            f"{name}: mutated_sequence lengths are not all {len(wildtype)}: {sorted(lengths)}"
        )
    positions = frame["position"].to_numpy(int)
    if positions.min() < 1 or positions.max() > len(wildtype):
        raise ValueError(
            f"{name}: position out of range 1..{len(wildtype)} "
            f"(observed {positions.min()}..{positions.max()})"
        )
    expected = np.frombuffer(wildtype.encode(), dtype="S1")[positions - 1]
    observed = frame["wt_aa"].to_numpy(str).astype("S1")
    if not np.array_equal(expected, observed):
        bad = int((expected != observed).sum())
        raise ValueError(
            f"{name}: {bad} of {len(frame)} rows disagree with the reconstructed wild-type "
            "sequence at their own position; the file mixes variants of different sequences"
        )
    return wildtype
