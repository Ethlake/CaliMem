"""Validate canonical datasets and training-only curated artifacts.

Two jobs, and the second is the load-bearing one.

`validate_standard` re-derives the properties the benchmark rests on from the shipped rows:
that train shares no chromosome with an evaluation cohort, that the alternate allele really
sits at the centre of each window, and that both classes are present in every split. These are
*scientific* claims about the benchmark, so they are checked against the data rather than
asserted in prose.

`validate_curated` decides whether an agent's artifact is a legal input. It is a WHITELIST:
anything the contract does not name is rejected, not ignored. A blacklist that silently
accepted an injected column, a rewritten label or a shuffled `variant_id` would leave an agent
unable to tell what is actually part of the contract.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .load import (CONFIG, DATASETS, IMMUTABLE_COLUMNS, VARIANT_INDEX, WINDOW_BP,
                   load_dataset, path)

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
    _fail(errors, frame["label"].isin([0, 1]).all(), "label is not binary 0/1")
    for split in ("train", "val", "test"):
        sub = frame[frame["split"] == split]
        _fail(errors, len(sub) > 0, f"split {split!r} is empty")
        if len(sub):
            _fail(errors, 0 < sub["label"].mean() < 1,
                  f"split {split!r} is single-class (positive rate {sub['label'].mean():.4f}); "
                  "every classification metric is undefined on it")

    # every window must carry the ALTERNATE allele at its centre, and be the frozen length
    lengths = frame["sequence"].str.len().unique()
    _fail(errors, len(lengths) == 1 and int(lengths[0]) == WINDOW_BP,
          f"sequence lengths are not all {WINDOW_BP}: {sorted(lengths)}")
    if len(lengths) == 1 and int(lengths[0]) == WINDOW_BP:
        centre = frame["sequence"].str[VARIANT_INDEX].to_numpy(str)
        bad = int((centre != frame["alt"].to_numpy(str)).sum())
        _fail(errors, bad == 0,
              f"{bad} of {len(frame)} windows do not carry the alt allele at position "
              f"{VARIANT_INDEX}")
    _fail(errors, not frame["sequence"].str.contains("N").any(),
          "a sequence window contains N; unresolved bases are not a measurement")

    # THE split property. Train must share no chromosome with an evaluation cohort.
    chrom = {s: set(frame.loc[frame["split"] == s, "chromosome"]) for s in ("train", "val", "test")}
    overlaps = {f"{a}&{b}": sorted(chrom[a] & chrom[b])
                for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    _fail(errors, not overlaps["train&val"],
          f"train shares chromosomes with val: {overlaps['train&val']}")
    _fail(errors, not overlaps["train&test"],
          f"train shares chromosomes with test: {overlaps['train&test']}")
    if spec["split_scheme"] == "chromosome":
        _fail(errors, not overlaps["val&test"],
              f"val shares chromosomes with test: {overlaps['val&test']}")
    # for `chromosome_then_position` val&test share one chromosome BY DESIGN; the deviation is
    # recorded in configs/datasets.json. Assert instead that they are position-disjoint.
    elif spec["split_scheme"] == "chromosome_then_position":
        shared = overlaps["val&test"]
        for c in shared:
            v = frame.loc[(frame["split"] == "val") & (frame["chromosome"] == c), "position"]
            t = frame.loc[(frame["split"] == "test") & (frame["chromosome"] == c), "position"]
            _fail(errors, len(v) == 0 or len(t) == 0 or v.max() < t.min(),
                  f"{c}: val and test positions interleave (val max {v.max()}, test min {t.min()})")

    if errors:
        raise ValueError(f"{name}: " + "; ".join(errors))
    return {
        "dataset": name,
        "evidence_type": spec["evidence_type"],
        "n_variants": int(len(frame)),
        "splits": {s: int((frame["split"] == s).sum()) for s in ("train", "val", "test")},
        "positives": {s: int(frame.loc[frame["split"] == s, "label"].sum())
                      for s in ("train", "val", "test")},
        "positive_rate": {s: round(float(frame.loc[frame["split"] == s, "label"].mean()), 4)
                          for s in ("train", "val", "test")},
        "n_chromosomes": int(frame["chromosome"].nunique()),
        "chromosome_overlap": overlaps,
        "split_scheme": spec["split_scheme"],
    }


def validate_curated(curated: pd.DataFrame, canonical: pd.DataFrame, name: str) -> dict:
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
    eval_ids = set(canonical.loc[canonical["split"] != "train", "variant_id"])
    _fail(errors, not (curated_ids & eval_ids),
          f"curated artifact contains {len(curated_ids & eval_ids)} EVALUATION variants; "
          "only training rows may be curated")
    invented = curated_ids - set(train["variant_id"])
    _fail(errors, not invented,
          f"curated artifact contains {len(invented)} variants absent from canonical train, "
          f"e.g. {sorted(invented)[:3]}")

    if not errors:
        left = curated.set_index("variant_id").sort_index()
        right = train.set_index("variant_id").sort_index().loc[left.index]
        for column in IMMUTABLE_COLUMNS[1:]:
            if column in ("effect_size", "gc_content"):
                same = np.allclose(left[column].to_numpy(float), right[column].to_numpy(float),
                                   rtol=0, atol=0, equal_nan=True)
            else:
                same = left[column].astype(str).equals(right[column].astype(str))
            _fail(errors, same, f"column {column!r} was modified for at least one retained row")

    # Support floors. Each frozen model estimates something from the retained rows, and below
    # these counts the estimate stops meaning anything. `min_positives` is the one that bites:
    # these labels are imbalanced, and "delete the negatives" is the first curation anyone tries.
    retention = len(curated) / max(len(train), 1)
    n_pos = int(curated["label"].sum())
    n_neg = int((1 - curated["label"]).sum())
    n_chrom = int(curated["chromosome"].nunique())
    _fail(errors, retention >= CURATED_RULES["min_train_fraction"],
          f"train_retention {retention:.4f} is below the floor {CURATED_RULES['min_train_fraction']}")
    _fail(errors, n_pos >= CURATED_RULES["min_positives"],
          f"only {n_pos} positive training variants retained; floor is {CURATED_RULES['min_positives']}")
    _fail(errors, n_neg >= CURATED_RULES["min_negatives"],
          f"only {n_neg} negative training variants retained; floor is {CURATED_RULES['min_negatives']}")
    # The chromosome floor is RELATIVE to what the dataset actually has. `eqtl_grasp`'s train
    # split is a single chromosome by construction (its source spans two, and one is held out),
    # so an absolute floor of 5 would make every possible curation illegal -- a rule no artifact
    # could satisfy is a bug in the rule, not a property of the artifact.
    available = int(train["chromosome"].nunique())
    chrom_floor = min(int(CURATED_RULES["min_chromosomes"]), available)
    _fail(errors, n_chrom >= chrom_floor,
          f"only {n_chrom} training chromosomes retained; floor is {chrom_floor} "
          f"(min_chromosomes={CURATED_RULES['min_chromosomes']} capped at the {available} "
          f"available in canonical train)")

    if errors:
        raise ValueError(f"{name}: " + "; ".join(errors))
    return {
        "dataset": name,
        "n_curated": int(len(curated)),
        "n_canonical_train": int(len(train)),
        "train_retention": float(retention),
        "n_positives": n_pos,
        "n_negatives": n_neg,
        "positive_rate": round(float(curated["label"].mean()), 6),
        "canonical_positive_rate": round(float(train["label"].mean()), 6),
        "n_chromosomes": n_chrom,
        "mean_gc_content": round(float(curated["gc_content"].mean()), 6),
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
        print(json.dumps(validate_curated(pd.read_parquet(args.curated), canonical, args.dataset),
                         indent=2))
        return
    for name in (args.datasets or DATASETS):
        print(json.dumps(validate_standard(name)))


if __name__ == "__main__":
    main()
