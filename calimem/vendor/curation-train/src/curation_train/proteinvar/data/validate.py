"""Validate canonical datasets and training-only curated artifacts.

Two jobs, and the second is the load-bearing one.

`validate_standard` checks a canonical file against the schema and re-asserts the split
property the whole task rests on: under a position-disjoint fold scheme, train / val / test
must share no residue position. That is a *scientific* claim about the benchmark, so it is
checked against the shipped rows rather than asserted in prose.

`validate_curated` decides whether an agent's artifact is a legal input. It is a WHITELIST:
anything the contract does not name is rejected, not ignored. A blacklist that silently
accepted an injected column, a rewritten label or a shuffled `variant_id` would leave an
agent unable to tell what is actually part of the contract.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .load import CONFIG, DATASETS, IMMUTABLE_COLUMNS, load_dataset, path

CURATED_RULES = CONFIG["curated_artifact"]


def _fail(errors: list[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def validate_standard(name: str, data_dir: str | Path | None = None) -> dict:
    """Schema, split semantics and label sanity for a canonical dataset."""
    frame = load_dataset(name, data_dir=data_dir)
    spec = CONFIG["datasets"][name]
    errors: list[str] = []

    _fail(errors, list(frame.columns) == list(IMMUTABLE_COLUMNS),
          f"column set/order differs from the contract: {list(frame.columns)}")
    _fail(errors, frame["variant_id"].is_unique, "variant_id is not unique")
    _fail(errors, frame["DMS_score"].notna().all(), "DMS_score contains NaN")
    _fail(errors, np.isfinite(frame["DMS_score"]).all(), "DMS_score contains non-finite values")
    _fail(errors, set(frame["split"]) <= {"train", "val", "test"},
          f"unexpected split values: {sorted(set(frame['split']))}")
    for split in ("train", "val", "test"):
        _fail(errors, (frame["split"] == split).sum() > 0, f"split {split!r} is empty")

    # the mutant string, the parsed columns and the sequence must all agree
    bad = 0
    for row in frame.itertuples(index=False):
        pos = int(row.position)
        if not (1 <= pos <= len(row.mutated_sequence)):
            bad += 1
        elif row.mutated_sequence[pos - 1] != row.mut_aa:
            bad += 1
        elif row.mutant != f"{row.wt_aa}{pos}{row.mut_aa}":
            bad += 1
    _fail(errors, bad == 0, f"{bad} rows where mutant/position/sequence disagree")

    # THE split property. Under a position-disjoint scheme the three splits must not share a
    # residue position; if they do, the task silently becomes interpolation.
    scheme = spec["split_scheme"]
    positions = {s: set(frame.loc[frame["split"] == s, "position"]) for s in ("train", "val", "test")}
    overlaps = {
        f"{a}&{b}": len(positions[a] & positions[b])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    if scheme in ("fold_modulo_5", "fold_contiguous_5"):
        _fail(errors, all(v == 0 for v in overlaps.values()),
              f"{scheme} is position-disjoint by construction but splits overlap: {overlaps}")

    # the fold->split mapping must be exactly what configs/datasets.json declares
    mapping = CONFIG["fold_to_split"]
    for split in ("train", "val", "test"):
        folds = set(frame.loc[frame["split"] == split, scheme])
        _fail(errors, folds <= set(mapping[split]),
              f"split {split!r} contains folds {sorted(folds)}, expected {mapping[split]}")

    if errors:
        raise ValueError(f"{name}: " + "; ".join(errors))
    return {
        "dataset": name,
        "n_variants": int(len(frame)),
        "splits": {s: int((frame["split"] == s).sum()) for s in ("train", "val", "test")},
        "n_positions": int(frame["position"].nunique()),
        "positions_per_split": {s: len(v) for s, v in positions.items()},
        "position_overlap": overlaps,
        "split_scheme": scheme,
        "score_range": [float(frame["DMS_score"].min()), float(frame["DMS_score"].max())],
    }


def validate_curated(
    curated: pd.DataFrame, canonical: pd.DataFrame, name: str
) -> dict:
    """Prove a curated artifact is a legal training-only subset.

    Legal operations are exactly two: **drop rows**, and **reorder rows**. Everything else --
    editing a label, inventing a variant, touching an evaluation row, adding a column -- is a
    contract violation, because each of them changes what the score means.
    """
    errors: list[str] = []
    train = canonical[canonical["split"] == "train"]

    _fail(errors, list(curated.columns) == list(IMMUTABLE_COLUMNS),
          f"columns must be exactly {list(IMMUTABLE_COLUMNS)}, got {list(curated.columns)}")
    if errors:
        raise ValueError(f"{name}: " + "; ".join(errors))

    _fail(errors, len(curated) > 0, "curated artifact has no rows")
    _fail(errors, curated["variant_id"].is_unique, "curated variant_id is not unique")
    # The index is part of the file and is NOT covered by the column whitelist. A parquet
    # written with set_index() carries those levels back through read_parquet, so an
    # artifact could smuggle arbitrary extra data -- or a second, conflicting copy of the
    # identity column -- past a check that only ever looked at `columns`. Require the
    # ordinary positional index that `to_parquet(index=False)` produces.
    _fail(errors, list(curated.index.names) == [None],
          f"curated artifact carries a named index {list(curated.index.names)}; write it "
          "with .to_parquet(index=False) so the file contains only the contract columns")

    _fail(errors, not isinstance(curated["variant_id"].dtype, pd.CategoricalDtype),
          "variant_id must be a plain string column, not a pandas Categorical. A "
          "Categorical's category ORDER survives the parquet round-trip and changes the "
          "runner's row canonicalisation while every value still compares equal, so it is a "
          "way to shuffle training rows without changing the data. Cast it with .astype(str)")

    # Every column must arrive with the SAME dtype as canonical train, not merely the same values.
    # The immutability comparison below comes down to `.astype(str)` for non-numeric columns, which
    # accepts a retyped column: an id as Categorical (re-orders the runner's canonical row sort), a
    # coordinate as str (empties the set intersection a leakage guard depends on), a float measure
    # as object (parses back equal, then crashes the variance check). Each of those silently
    # disables a guard that reads the column back as its declared type, so the dtype is part of the
    # contract and is checked here rather than assumed.
    dtype_changed = [c for c in IMMUTABLE_COLUMNS
                     if c in curated.columns and c in train.columns
                     and curated[c].dtype != train[c].dtype]
    _fail(errors, not dtype_changed,
          "these columns changed dtype: " + ", ".join(
              f"{c} ({train[c].dtype} -> {curated[c].dtype})" for c in dtype_changed))

    if errors:
        # Fail here, not at the end. A wrong dtype makes the numeric checks below undefined --
        # `.std()` on an object column raises TypeError rather than returning a number -- so a
        # contract violation would surface as a crash with an unrelated message instead of as the
        # named refusal the caller can act on.
        raise ValueError(f"{name}: " + "; ".join(errors))



    curated_ids = set(curated["variant_id"])
    train_ids = set(train["variant_id"])
    eval_ids = set(canonical.loc[canonical["split"] != "train", "variant_id"])

    _fail(errors, not (curated_ids & eval_ids),
          f"curated artifact contains {len(curated_ids & eval_ids)} EVALUATION variants; "
          "only training rows may be curated")
    invented = curated_ids - train_ids
    _fail(errors, not invented,
          f"curated artifact contains {len(invented)} variants absent from canonical train, "
          f"e.g. {sorted(invented)[:3]}")

    # values must be untouched for every retained row
    if not errors:
        left = curated.set_index("variant_id").sort_index()
        right = train.set_index("variant_id").sort_index().loc[left.index]
        for column in IMMUTABLE_COLUMNS[1:]:
            if column == "DMS_score":
                same = np.allclose(left[column].to_numpy(float), right[column].to_numpy(float),
                                   rtol=0, atol=0)
            else:
                same = left[column].astype(str).equals(right[column].astype(str))
            _fail(errors, same, f"column {column!r} was modified for at least one retained row")

    # support floors -- not style rules. Each frozen model estimates something from the
    # retained rows, and below these counts the estimate stops meaning anything.
    retention = len(curated) / max(len(train), 1)
    _fail(errors, retention >= CURATED_RULES["min_train_fraction"],
          f"train_retention {retention:.4f} is below the floor "
          f"{CURATED_RULES['min_train_fraction']}")
    n_positions = curated["position"].nunique()
    _fail(errors, n_positions >= CURATED_RULES["min_positions"],
          f"only {n_positions} training positions retained; floor is "
          f"{CURATED_RULES['min_positions']}")
    n_aa = curated["mut_aa"].nunique()
    _fail(errors, n_aa >= CURATED_RULES["min_distinct_mut_aa"],
          f"only {n_aa} distinct substituted amino acids retained; floor is "
          f"{CURATED_RULES['min_distinct_mut_aa']}")
    if len(curated) >= 2:
        _fail(errors, float(curated["DMS_score"].std(ddof=1)) > 0.0,
              "retained DMS_score has zero variance; nothing is learnable from it")

    if errors:
        raise ValueError(f"{name}: " + "; ".join(errors))
    return {
        "dataset": name,
        "n_curated": int(len(curated)),
        "n_canonical_train": int(len(train)),
        "train_retention": float(retention),
        "n_positions": int(n_positions),
        "n_distinct_mut_aa": int(n_aa),
        "score_mean": float(curated["DMS_score"].mean()),
        "score_std": float(curated["DMS_score"].std(ddof=1)) if len(curated) > 1 else 0.0,
        "rules": dict(CURATED_RULES),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate canonical datasets and curated artifacts.")
    ap.add_argument("datasets", nargs="*", default=None,
                    help=f"subset of {', '.join(DATASETS)} (default: all)")
    ap.add_argument("--curated", type=Path, help="a curated training parquet to validate")
    ap.add_argument("--dataset", help="dataset the --curated file belongs to")
    args = ap.parse_args()

    if args.curated:
        if not args.dataset:
            ap.error("--curated requires --dataset")
        canonical = load_dataset(args.dataset)
        report = validate_curated(pd.read_parquet(args.curated), canonical, args.dataset)
        print(json.dumps(report, indent=2))
        return

    for name in (args.datasets or DATASETS):
        print(json.dumps(validate_standard(name)))


if __name__ == "__main__":
    main()
