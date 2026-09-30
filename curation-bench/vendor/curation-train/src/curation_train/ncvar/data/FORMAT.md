# Data format and the curated-artifact contract

One parquet per dataset, one row per single-nucleotide variant. Load with
`data.load.load_dataset(alias)` rather than reading the files by hand: it returns a **copy** (so a
curation function mutating the frame cannot poison the next caller) and asserts the column contract
on every call.

## Schema

Exactly these eleven columns, in this order. `data.load.IMMUTABLE_COLUMNS` is the authority, and both
validators compare against it by identity — an extra column, a missing one, or a reordering is an
error, not a warning.

| column | dtype | meaning |
|---|---|---|
| `variant_id` | object | `{chrom}:{position}:{ref}>{alt}`, e.g. `chr1:1055035:T>C`. Unique. The join key for everything. |
| `chromosome` | object | `chr1` … `chr22`, `chrX`, `chrY` |
| `position` | int64 | **0-based** coordinate; the reference base is `genome[chromosome][position]` |
| `ref` | object | reference allele, one of ACGT |
| `alt` | object | alternate allele, one of ACGT |
| `sequence` | object | 501 bp of hg38 centred on the variant, **carrying the ALT allele at index 250** |
| `label` | int32 | **the target.** 1 = functional effect, 0 = not. Definition differs per dataset — see DATASETS.md |
| `effect_size` | float64 | continuous MPRA log2 fold change where one exists; `null` for the clinical and eQTL datasets |
| `consequence` | object | Ensembl VEP molecular consequence (ClinVar/eQTL) or `mpra_assayed` |
| `gc_content` | float64 | GC fraction of the 501 bp window, precomputed |
| `split` | object | `train` / `val` / `test`, chromosome-disjoint |

`label` is the scored target and is **binary**. `effect_size` is carried for inspection only — it is
null on two of three datasets, and no shipped model reads it. A curation may select on it where it
exists.

`gc_content` is precomputed and shipped for two reasons: so it cannot drift from `sequence`, and
because GC is the confounder this task most needs to be able to measure. `models/gc_logistic` reads
nothing else.

## The reference window

Not stored. Rows carry the **alternate**-allele window; the reference one is the same string with
`ref` put back at index 250, and `data.load.reference_sequence(frame)` reconstructs it. Deriving it
means the two alleles cannot drift apart, and it halves the size of the shipped file.

No shipped model computes a ref/alt **delta**. That is a deliberate restriction: delta scoring is
what the large track models (DeepSEA, Enformer, Borzoi) do, and it needs a pretrained multi-track
predictor this package does not ship — see `models/README.md`. The reference window is exposed so a
delta featurizer can be built on top.

## What is checked, and where

"It validates on load" would be an overstatement, so here is the exact division:

| check | where | cost |
|---|---|---|
| column set and order match the frozen contract | `load_dataset`, every call | O(1) |
| alt allele sits at index 250; all windows 501 bp; no `N` | `python -m data.validate` | O(n) |
| train shares no chromosome with val or test | `python -m data.validate` | O(n) |
| val/test position-disjointness where they share a chromosome | `python -m data.validate` | O(n) |
| both classes present in every split | `python -m data.validate` | O(n) |
| reference base matches hg38 for every row | `python -m data.prepare_data` (build time) | O(n) |

`load_dataset` deliberately skips the O(n) checks — it is called repeatedly inside a curation loop,
and a per-call full validation would be paid thousands of times to re-prove a property of a file
whose SHA-256 is already recorded in every result.

## What a curated artifact may be

One parquet, **training rows only**, for one dataset. Exactly two operations are legal:

1. **drop rows**
2. **reorder rows**

**Dtypes are part of the contract.** A curated artifact must carry every column with the *same
dtype* it has in canonical train, and `data/validate.py` refuses it otherwise. This is not
pedantry: the immutability check compares most columns as strings, so a retyped column passes it
while changing behaviour elsewhere. An id column shipped as a pandas `Categorical` keeps its own
category ORDER through the parquet round-trip and re-orders the runner's row canonicalisation
(measured at 5.2e-3 RMSE on `esol`/`rf_ecfp` — a score lottery, not a curation); a coordinate
column retyped to `str` empties the set intersection a leakage guard depends on, so the guard
reports 0 whatever the data says. Write the subset with `.to_parquet` and change nothing else and
this never comes up.


That is the entire contract. Values may not be edited, rows may not be invented, evaluation rows may
not appear, and columns may not be added — including a column that only annotates, because a model
that could read it is a model whose recipe changed.

`data/validate.py` enforces this as a **whitelist**: anything the contract does not name is rejected
rather than ignored.

### Support floors

Not style rules. Each frozen model estimates something from the retained rows, and below these counts
the estimate stops meaning anything.

| rule | value | why |
|---|---:|---|
| `min_train_fraction` | 0.10 | forbids the degenerate "delete almost everything" artifact. **0.10, not 0.25** — a 0.25 floor would have made 1:1 class balancing illegal on the two imbalanced datasets (6.9% positive retains 13.8%), forbidding a standard published technique exactly where imbalance makes it interesting |
| `min_positives` | 100 | **the one that bites.** These labels are 6–20% positive, and "delete the negatives" is the first curation anyone tries |
| `min_negatives` | 100 | the mirror image; a one-class training set is unlearnable |
| `min_chromosomes` | 5, **capped at what canonical train has** | the split is chromosome-disjoint, so a model that saw few chromosomes cannot be expected to transfer. The cap is not a loophole: `eqtl_grasp`'s train split is a single chromosome by construction, so an absolute floor of 5 would make *every* curation of it illegal, including the identity |

Validate before spending a fit:

```bash
python -m data.validate --curated curated_train.parquet --dataset clinvar_splice
```

`run_baseline.py` runs the same validator on `--data` and exits `3` if it fails, so an illegal
artifact cannot silently produce a score.

The validator's report includes `positive_rate` next to `canonical_positive_rate`, and
`mean_gc_content` — the two composition statistics a curation is most likely to move, surfaced so a
change is visible before it shows up as a score.

## Checking the shipped files

```bash
python -m data.validate                      # all three
python -m data.validate clinvar_splice       # one
```

`data/manifest.json` carries the SHA-256 of every publisher file consumed and every parquet
produced. `run_baseline.py` records the canonical file's hash in each result **and compares it to the
manifest** — a run against a substituted file is marked `benchmark_comparable: false` rather than
silently pooled.
