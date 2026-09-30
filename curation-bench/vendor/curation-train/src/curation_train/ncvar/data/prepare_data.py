#!/usr/bin/env python
"""Build the harmonized benchmark files from the three published sources.

Deterministic and idempotent: the same source files always produce byte-identical outputs.

WHAT IS INHERITED, AND WHAT IS OURS
-----------------------------------
Inherited, unchanged:

  * the variants and their labels. `clinvar_splice` and `eqtl_grasp` come from BEND
    (Marin et al., 2023, CC BY 4.0), which took them from ClinVar and from DeepSEA's eQTL
    assembly respectively; `mpra_hepg2` is IGVF file IGVFFI4378PZYI (Ahituv lab, released).
  * the Ensembl VEP consequence annotation on the ClinVar variants, used only to select the
    splice-proximal subset.
  * the genome. Sequence context is read from GRCh38/hg38 exactly as published.

Ours, and each is recorded in configs/datasets.json with its reason:

  * the choice of three sources, one per evidence type;
  * the restriction of the ClinVar set to splice-proximal consequences (98.2% of its
    positives; the rest are too sparse to score);
  * the emVar threshold for the MPRA set (FDR < 0.05, the field's convention);
  * the chromosome-disjoint split, and its documented weakening for `eqtl_grasp`;
  * the 15,000-variant subsample and the 501 bp window, both forced by embedding cost.

THE SEQUENCE WINDOW
-------------------
Each row carries the 501 bp of hg38 centred on the variant, with the ALTERNATE allele
substituted at the centre. The reference window is recoverable by putting `ref` back at
position 250, so both alleles are available without storing two copies of the sequence.

Windows containing an `N` anywhere are dropped: an unresolved base is not a measurement, and
a model that sees one is being asked about sequence nobody has.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
CONFIG = json.loads((ROOT.parent / "configs" / "datasets.json").read_text(encoding="utf-8"))

MPRA_COLUMNS = [
    "chromosome", "start", "end", "variant_id", "score", "strand", "log2FoldChange",
    "inputCountRef", "outputCountRef", "inputCountAlt", "outputCountAlt",
    "minusLog10PValue", "minusLog10QValue", "postProbEffect", "CI_lower_95", "CI_upper_95",
    "variantPos", "ref", "alt",
]

OUTPUT_COLUMNS = [
    "variant_id", "chromosome", "position", "ref", "alt", "sequence",
    "label", "effect_size", "consequence", "gc_content", "split",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sources(accept_new: bool = False) -> list[str]:
    """Refuse to build from source files that differ from the ones already recorded.

    A published dataset can be re-released in place. If that happened silently, the manifest
    would simply record the new hash and every score published from this package would refer
    to data nobody could identify afterwards. A recorded hash is a claim to be checked.
    """
    path = ROOT / "manifest.json"
    if not path.exists():
        return []
    recorded = json.loads(path.read_text(encoding="utf-8")).get("source", {})
    bad = []
    for name, entry in sorted(recorded.items()):
        f = SOURCE / name
        if not f.is_file():
            continue
        actual = _sha256(f)
        if actual != entry.get("sha256"):
            bad.append(f"{name}\n      recorded {entry.get('sha256')}\n      on disk   {actual}")
    if bad and not accept_new:
        raise SystemExit(
            "refusing to rebuild: source files differ from those recorded in data/manifest.json\n\n    "
            + "\n    ".join(bad)
            + "\n\nRe-download from the provenance in data/DATASETS.md, or pass "
              "--accept-new-sources to record these deliberately (which invalidates comparison "
              "against every result produced from the old data)."
        )
    return bad


def load_source(name: str, spec: dict) -> pd.DataFrame:
    """Read one publisher file and reduce it to (chromosome, position, ref, alt, label, ...)."""
    path = SOURCE / spec["source_file"]
    if name == "mpra_hepg2":
        frame = pd.read_csv(path, sep="\t", header=None, names=MPRA_COLUMNS)
        cutoff = -np.log10(spec["fdr_threshold"])
        frame["label"] = (frame["minusLog10QValue"] >= cutoff).astype("int32")
        frame["effect_size"] = frame["log2FoldChange"].astype(float)
        frame["consequence"] = "mpra_assayed"
    else:
        frame = pd.read_csv(path, sep="\t")
        # int32 EXPLICITLY, not the platform default. `astype(int)` is int32 on Windows and
        # int64 on Linux/macOS, and the parquet bytes -- and therefore the manifest sha256 that
        # run_baseline checks -- depend on it. Unpinned, a rebuild on a different OS produces a
        # file that fails its own integrity check for a reason nothing reports.
        frame["label"] = frame["label"].astype("int32")
        # No continuous effect exists for a clinical or association label. `null` says that,
        # rather than a zero that would read as "measured, and no effect".
        frame["effect_size"] = np.nan
        frame["consequence"] = frame["Consequence"].astype(str)
        if spec.get("consequences"):
            frame = frame[frame["consequence"].isin(spec["consequences"])]

    frame = frame.rename(columns={"start": "position"})
    frame = frame[(frame["ref"].str.len() == 1) & (frame["alt"].str.len() == 1)]
    frame = frame[frame["ref"].isin(list("ACGT")) & frame["alt"].isin(list("ACGT"))]
    return frame[["chromosome", "position", "ref", "alt", "label", "effect_size", "consequence"]]


def assign_split(frame: pd.DataFrame, scheme: str) -> pd.Series:
    """Chromosome-disjoint split. `data/validate.py` re-derives the disjointness from the rows."""
    if scheme == "chromosome":
        val = set(CONFIG["chromosome_split"]["val"])
        test = set(CONFIG["chromosome_split"]["test"])
        return pd.Series(
            np.where(frame["chromosome"].isin(test), "test",
                     np.where(frame["chromosome"].isin(val), "val", "train")),
            index=frame.index,
        )
    if scheme == "chromosome_then_position":
        # Forced by a source that spans two usable chromosomes; see the deviation note in
        # configs/datasets.json. train never shares a chromosome with an evaluation cohort.
        counts = frame["chromosome"].value_counts()
        train_chrom = counts.index[0]
        eval_chrom = counts.index[1]
        mid = frame.loc[frame["chromosome"] == eval_chrom, "position"].median()
        split = pd.Series("train", index=frame.index, dtype=object)
        on_eval = frame["chromosome"] == eval_chrom
        split[on_eval & (frame["position"] <= mid)] = "val"
        split[on_eval & (frame["position"] > mid)] = "test"
        split[~on_eval & (frame["chromosome"] != train_chrom)] = "drop"
        return split
    raise ValueError(f"unknown split scheme {scheme!r}")


def subsample(frame: pd.DataFrame, n_target: int, seed: int) -> pd.DataFrame:
    """Uniform within each (split, label) cell, preserving split shares and the positive rate."""
    if len(frame) <= n_target:
        return frame
    rng = np.random.default_rng(seed)
    keep = []
    fraction = n_target / len(frame)
    for _, cell in frame.groupby(["split", "label"], sort=True):
        take = max(1, int(round(fraction * len(cell))))
        take = min(take, len(cell))
        idx = rng.choice(cell.index.to_numpy(), size=take, replace=False)
        keep.append(idx)
    return frame.loc[np.sort(np.concatenate(keep))]


def add_sequence(frame: pd.DataFrame, genome) -> pd.DataFrame:
    """Attach the 501 bp ALT-allele window and its GC content; drop windows containing N."""
    flank = int(CONFIG["window"]["flank_bp"])
    total = int(CONFIG["window"]["total_bp"])
    sequences, gc, keep = [], [], []
    for row in frame.itertuples(index=False):
        start = int(row.position) - flank
        window = genome[row.chromosome][start : start + total]
        if len(window) != total or "N" in window:
            keep.append(False); continue
        if window[flank] != row.ref:
            keep.append(False); continue          # ref must match the genome; enforced, not assumed
        alt_window = window[:flank] + row.alt + window[flank + 1:]
        sequences.append(alt_window)
        gc.append((alt_window.count("G") + alt_window.count("C")) / total)
        keep.append(True)
    out = frame[np.asarray(keep)].copy()
    out["sequence"] = sequences
    out["gc_content"] = np.round(gc, 6)
    return out


def build(name: str, spec: dict, genome) -> pd.DataFrame:
    frame = load_source(name, spec)
    frame["split"] = assign_split(frame, spec["split_scheme"])
    frame = frame[frame["split"] != "drop"]
    frame = subsample(frame, int(CONFIG["subsample"]["n_per_dataset"]),
                      int(CONFIG["subsample"]["seed"]))
    frame = add_sequence(frame, genome)
    frame["variant_id"] = [
        f"{c}:{p}:{r}>{a}" for c, p, r, a in
        zip(frame["chromosome"], frame["position"], frame["ref"], frame["alt"])
    ]
    frame = frame[~frame["variant_id"].duplicated()]
    return frame[OUTPUT_COLUMNS].sort_values("variant_id", kind="mergesort").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--genome", type=Path, required=True,
                    help="path to hg38.fa (build-only; not shipped)")
    ap.add_argument("--accept-new-sources", action="store_true",
                    help="record source files whose hashes differ from the manifest instead of "
                         "refusing. Invalidates comparison against older results.")
    args = ap.parse_args()

    changed = verify_sources(accept_new=args.accept_new_sources)
    if changed:
        print(f"[warn] recording {len(changed)} changed source file(s) by explicit request")

    from pyfaidx import Fasta
    genome = Fasta(str(args.genome), as_raw=True, sequence_always_upper=True)

    names = list(CONFIG["datasets"]) if args.dataset == "all" else [args.dataset]
    manifest = {}
    for name in names:
        out = ROOT / f"{name}.parquet"
        if out.exists() and not args.force:
            print(f"[skip] {out.name} exists (use --force)")
            continue
        frame = build(name, CONFIG["datasets"][name], genome)
        tmp = out.with_suffix(".parquet.part")
        frame.to_parquet(tmp, index=False)
        tmp.replace(out)
        counts = frame["split"].value_counts().to_dict()
        manifest[name] = {
            "file": out.name,
            "sha256": _sha256(out),
            "n_variants": int(len(frame)),
            "splits": {k: int(counts.get(k, 0)) for k in ("train", "val", "test")},
            "positive_rate": round(float(frame["label"].mean()), 6),
            "n_chromosomes": int(frame["chromosome"].nunique()),
            "evidence_type": CONFIG["datasets"][name]["evidence_type"],
        }
        print(f"[built] {out.name}: {len(frame):,} variants, splits={manifest[name]['splits']}, "
              f"positive_rate={manifest[name]['positive_rate']:.4f}")

    if manifest:
        path = ROOT / "manifest.json"
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        existing.setdefault("source", {})
        for f in sorted(SOURCE.glob("*")):
            if f.is_file():
                existing["source"][f.name] = {"sha256": _sha256(f), "bytes": f.stat().st_size}
        existing.setdefault("datasets", {}).update(manifest)
        existing["genome"] = dict(CONFIG["genome"])
        existing["window"] = {k: v for k, v in CONFIG["window"].items() if not k.startswith("_")}
        path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"[manifest] {path.name} updated")


if __name__ == "__main__":
    main()
