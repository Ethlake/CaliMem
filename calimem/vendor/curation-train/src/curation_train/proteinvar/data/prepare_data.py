#!/usr/bin/env python
"""Build the harmonized benchmark files from the ProteinGym source archives.

Deterministic and idempotent: the same source zips always produce byte-identical outputs.

WHAT IS INHERITED, AND WHAT IS OURS
-----------------------------------
Everything scientific is ProteinGym's (Notin et al., NeurIPS 2023 Datasets & Benchmarks;
Zenodo 10.5281/zenodo.15293562, v1.3, MIT):

  * the DMS assay measurements themselves (`DMS_score`) and the mutated sequences;
  * the binarization cutoff (`DMS_score_bin`);
  * **the cross-validation fold assignments** -- `fold_random_5`, `fold_modulo_5` and
    `fold_contiguous_5` are ProteinGym's own supervised-benchmark splits, copied verbatim.
    This is the single most important thing this package inherits rather than invents: the
    split design is the scientific unit of this task, and ProteinGym already settled it.

Ours is only:

  * the choice of four assays out of 217 (see data/DATASETS.md for the adoption argument);
  * the mapping from 5 CV folds to a fixed train/val/test partition (below);
  * parsed convenience columns (`position`, `wt_aa`, `mut_aa`) derived from `mutant`.

THE FOLD -> SPLIT MAPPING
-------------------------
ProteinGym's supervised protocol is 5-fold cross-validation. A curation benchmark needs a
*fixed* train / val / test partition instead: the agent iterates against validation and the
test split is scored once, at the end, on a curation locked without test feedback.

    folds {0, 1, 2} -> train      folds {3} -> val      folds {4} -> test

This preserves the meaning of the scheme it is derived from. Under `fold_modulo_5` the folds
are POSITION-DISJOINT, so train, val and test share no residue position -- a genuine
"unseen position" extrapolation, which is the generalisation this task actually cares about
and the one the ProteinGym paper singles out as much harder than random. `data/validate.py`
asserts the disjointness rather than trusting this comment.

All three fold columns are carried through to the harmonized files so the difficulty axis
remains inspectable, but the frozen recipe scores one scheme, named per dataset in
`configs/datasets.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
CONFIG = json.loads((ROOT.parent / "configs" / "datasets.json").read_text(encoding="utf-8"))

MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_single(mutant: str) -> tuple[str, int, str]:
    m = MUT.match(str(mutant))
    if not m:
        raise ValueError(f"not a single substitution: {mutant!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def build(name: str, spec: dict, reference: pd.DataFrame) -> pd.DataFrame:
    assay = spec["proteingym_id"]
    scheme = spec["split_scheme"]

    with zipfile.ZipFile(SOURCE / "cv_folds_singles_substitutions.zip") as z:
        member = next(n for n in z.namelist() if n.endswith(f"/{assay}.csv"))
        frame = pd.read_csv(io.BytesIO(z.read(member)))

    # SINGLE substitutions only. The multiples file is a different task (epistasis) with its
    # own fold file; mixing them would make `position` ill-defined and silently change the
    # split semantics, since a double mutant spans two positions and cannot be position-disjoint.
    frame = frame[~frame["mutant"].astype(str).str.contains(":")].copy()

    parsed = [_parse_single(m) for m in frame["mutant"]]
    frame["wt_aa"] = [p[0] for p in parsed]
    frame["position"] = [p[1] for p in parsed]
    frame["mut_aa"] = [p[2] for p in parsed]

    target = reference.loc[assay, "target_seq"]
    bad = [
        (m, p, w) for m, (w, p, _) in zip(frame["mutant"], parsed)
        if not (1 <= p <= len(target)) or target[p - 1] != w
    ]
    if bad:
        raise ValueError(f"{assay}: {len(bad)} mutants disagree with target_seq, e.g. {bad[:3]}")

    fold = frame[scheme].to_numpy()
    split = np.where(np.isin(fold, [0, 1, 2]), "train", np.where(fold == 3, "val", "test"))
    frame["split"] = split

    # A stable per-row identity that survives reordering and subsetting. Curation may drop and
    # reorder rows; every downstream identity hash is keyed on this rather than row position.
    frame["variant_id"] = [f"{assay}:{m}" for m in frame["mutant"]]

    columns = ["variant_id", "mutant", "wt_aa", "position", "mut_aa", "mutated_sequence",
               "DMS_score", "DMS_score_bin", "split",
               "fold_random_5", "fold_modulo_5", "fold_contiguous_5"]
    out = frame[columns].sort_values("variant_id", kind="mergesort").reset_index(drop=True)
    out.attrs["assay"] = assay
    return out


def verify_sources(accept_new: bool = False) -> list[str]:
    """Refuse to build from source archives that differ from the ones already recorded.

    Zenodo records can be re-released under the same DOI, and an upstream fix to one assay
    would otherwise flow silently into a rebuilt benchmark: the manifest would simply record
    the new hash, and every published score would now refer to data nobody can identify. So a
    recorded hash is treated as a claim to be checked, not a field to be overwritten.

    A mismatch is a decision for a human -- the new data may well be better -- so it raises with
    both hashes rather than guessing. `--accept-new-sources` records the new ones deliberately.
    """
    path = ROOT / "manifest.json"
    if not path.exists():
        return []
    recorded = json.loads(path.read_text(encoding="utf-8")).get("source", {})
    mismatched = []
    for name, entry in sorted(recorded.items()):
        f = SOURCE / name
        if not f.is_file():
            continue
        actual = _sha256(f)
        if actual != entry.get("sha256"):
            mismatched.append(
                f"{name}\n      recorded {entry.get('sha256')}\n      on disk   {actual}"
            )
    if mismatched and not accept_new:
        raise SystemExit(
            "refusing to rebuild: source archives differ from the ones recorded in "
            f"data/manifest.json\n\n    " + "\n    ".join(mismatched) + "\n\n"
            "The upstream release may have changed. Re-download from the Zenodo record, or "
            "pass --accept-new-sources to record these deliberately (which invalidates "
            "comparison against every result produced from the old data)."
        )
    return mismatched


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--accept-new-sources", action="store_true",
                    help="record source archives whose hashes differ from the manifest, "
                         "instead of refusing. Invalidates comparison against older results.")
    args = ap.parse_args()

    changed = verify_sources(accept_new=args.accept_new_sources)
    if changed:
        print(f"[warn] recording {len(changed)} changed source archive(s) by explicit request")

    reference = pd.read_csv(SOURCE / "DMS_substitutions.csv").set_index("DMS_id")
    names = list(CONFIG["datasets"]) if args.dataset == "all" else [args.dataset]

    manifest = {}
    for name in names:
        spec = CONFIG["datasets"][name]
        out = ROOT / f"{name}.parquet"
        if out.exists() and not args.force:
            print(f"[skip] {out.name} exists (use --force)")
            continue
        frame = build(name, spec, reference)
        tmp = out.with_suffix(".parquet.part")
        frame.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(out)
        counts = frame["split"].value_counts().to_dict()
        manifest[name] = {
            "file": out.name,
            "sha256": _sha256(out),
            "n_variants": int(len(frame)),
            "splits": {k: int(counts.get(k, 0)) for k in ("train", "val", "test")},
            "n_positions": int(frame["position"].nunique()),
            "proteingym_id": spec["proteingym_id"],
            "split_scheme": spec["split_scheme"],
        }
        print(f"[built] {out.name}: {len(frame)} variants, splits={manifest[name]['splits']}, "
              f"{manifest[name]['n_positions']} positions")

    if manifest:
        path = ROOT / "manifest.json"
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        existing.setdefault("source", {})
        for f in sorted(SOURCE.glob("*")):
            if f.is_file():
                existing["source"][f.name] = {"sha256": _sha256(f), "bytes": f.stat().st_size}
        existing.setdefault("datasets", {}).update(manifest)
        existing["proteingym"] = {
            "zenodo_doi": "10.5281/zenodo.15293562",
            "version": "1.3",
            "license": "MIT",
            "citation": "Notin et al., ProteinGym, NeurIPS 2023 Datasets & Benchmarks",
        }
        path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"[manifest] {path.name} updated")


if __name__ == "__main__":
    main()
