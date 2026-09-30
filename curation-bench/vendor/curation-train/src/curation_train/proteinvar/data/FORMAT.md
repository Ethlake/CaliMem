# Data format and the curated-artifact contract

One parquet per dataset, one row per single amino-acid substitution. Load with
`data.load.load_dataset(alias)` rather than reading the files by hand: it returns a **copy** (so a
curation function mutating the frame cannot poison the next caller) and asserts the column contract on
every call.

What is checked where, precisely — because "it validates on load" would be an overstatement:

| check | where | cost |
|---|---|---|
| column set and order match the frozen contract | `load_dataset`, every call | O(1) |
| wild-type reconstruction agrees with every row's `wt_aa`; one sequence length; positions in range | `target_sequence`, every call | O(n), 14–73 ms |
| `mutated_sequence[position-1] == mut_aa` on every row; splits share no residue position; folds map as configured | `python -m data.validate` | O(n), run it explicitly |

`load_dataset` deliberately does **not** run the O(n) checks — it is called repeatedly inside a curation
loop, and a per-call full validation would be paid thousands of times to re-prove a property of a file
whose SHA-256 is already recorded in every result.

## Schema

Exactly these twelve columns, in this order. `data.load.IMMUTABLE_COLUMNS` is the authority, and both
validators compare against it by identity — an extra column, a missing one, or a reordering is an error,
not a warning.

| column | dtype | meaning |
|---|---|---|
| `variant_id` | object | `{ProteinGym_ID}:{mutant}`, e.g. `BLAT_ECOLX_Firnberg_2014:A123C`. Unique. The join key for everything. |
| `mutant` | object | ProteinGym's substitution string, `{wt_aa}{position}{mut_aa}` |
| `wt_aa` | object | wild-type residue, one letter |
| `position` | int64 | 1-based residue index into the sequence |
| `mut_aa` | object | substituted residue, one letter |
| `mutated_sequence` | object | the full protein sequence carrying this one substitution |
| `DMS_score` | float64 | **the label.** The assay measurement, on ProteinGym's scale for that assay |
| `DMS_score_bin` | int64 | ProteinGym's binarization, 1 = functional. Provided for reference; **not** the scored target |
| `split` | object | `train` / `val` / `test`, derived from `fold_modulo_5` via `configs/datasets.json` |
| `fold_random_5` | int64 | ProteinGym's random-CV fold (interpolation) — carried for provenance, unused |
| `fold_modulo_5` | int64 | ProteinGym's position-modulo fold — **this is what `split` is built from** |
| `fold_contiguous_5` | int64 | ProteinGym's contiguous-segment fold — carried for provenance, unused |

`DMS_score` is a **regression** target and is scored as one. `DMS_score_bin` exists because two metrics
in the panel (AUC, MCC) need a binary reference; the model never sees it and is never fitted against it.

Scales differ per assay by design — `pten_human` runs −5.75 to 2.82, `cp2c9_human` −0.05 to 1.30 — so
no metric in the scored panel is scale-dependent in a way that would let one assay dominate. RMSE is
reported but is not comparable across datasets, and `metrics/README.md` says so where it is defined.

## The wild-type sequence

Not stored as a column. `data.load.target_sequence(alias)` reconstructs it by taking one row and
reverting its single substitution, then checks the result against **every** row: each row's `wt_aa` must
be the residue the reconstruction carries at that row's position, all mutated sequences must share one
length, and every position must be in range. A row belonging to a different protein, an off-by-one in
the position index, or a mis-joined assay is caught here rather than surfacing later as a quietly wrong
feature matrix. It costs 14–73 ms per dataset.

`data/validate.py` checks the complementary direction — that `mutated_sequence[position-1] == mut_aa`,
on all 21,833 rows — so between them both halves of the substitution are verified against the sequence.

Storing a 490-character string 6,142 times would be the alternative; reconstructing it means there is no
second copy that could drift out of sync with the variants.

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


That is the entire contract. Values may not be edited, rows may not be invented, evaluation rows may not
appear, and columns may not be added — including a column that would merely *annotate* rows, because a
model that can read it is a model whose recipe changed.

`data/validate.py` enforces this as a **whitelist**: anything the contract does not name is rejected
rather than ignored. It refuses a modified `DMS_score` at zero tolerance (`rtol=0, atol=0`), any
`variant_id` absent from canonical train, any evaluation `variant_id`, duplicates, and a changed column
set or order.

### Support floors

Not style rules. Each frozen model estimates something from the retained rows, and below these counts
the estimate stops meaning anything.

| rule | value | why |
|---|---:|---|
| `min_train_fraction` | 0.25 | forbids the degenerate "delete almost everything" artifact |
| `min_positions` | 30 | **the important one.** Evaluation positions are disjoint from training positions, so a model can only transfer across residues if it has seen enough distinct residue contexts to learn from |
| `min_distinct_mut_aa` | 10 | with fewer substituted amino acids, substitution-chemistry features are estimated from a set that cannot span the property space |
| non-zero score variance | — | a retained set with one distinct label is unlearnable; every model degenerates to a constant |

Validate before spending a fit on it:

```bash
python -m data.validate --curated curated_train.parquet --dataset blat_ecolx
```

`run_baseline.py` runs the same validator on `--data` and exits `3` if it fails, so an illegal artifact
cannot silently produce a score.

## Checking the shipped files

```bash
python -m data.validate                 # all four datasets
python -m data.validate blat_ecolx      # one
```

This re-derives, rather than assumes, the claim the task rests on: that `train`, `val` and `test` share
no residue position. It also checks that `mutant`, `position`, `wt_aa`, `mut_aa` and
`mutated_sequence` all agree row by row — that the character at `position` in `mutated_sequence` really
is `mut_aa`, on all 21,833 rows.

`data/manifest.json` carries the SHA-256 of every publisher archive consumed and every parquet produced.
`run_baseline.py` records the canonical file's hash in each result, so a result can be traced to the
exact bytes it was computed from.
