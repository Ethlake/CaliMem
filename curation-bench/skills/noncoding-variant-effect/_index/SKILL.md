# Non-Coding Variant-Effect Curation — Knowledge Reference

The model, its recipe, the split map, and the metrics are **frozen**. Your action space is
exactly one thing: **which training rows to keep**, matched on `variant_id`. There is no
feature mask in this domain and no `--features` flag. Rows may be dropped and reordered;
reordering is neutralised by the runner, so in practice the only lever is the drop.

What follows is background on what makes a set of non-coding variants easy or hard to learn
from. It is knowledge, not a task list — and unusually for a knowledge base, **most of it is a
record of things that did not work.** Every lever below was measured on the shipped cohorts
under the frozen recipe, against a *measured* null band (see **On noise**); the deltas live on
each card and the verdicts are kept verbatim.

## Before any lever: is this cell even movable?

**Compute rows-kept ÷ the fitted model's feature dimension and record it in FACTS at iter1.** Measured
in this suite against the correct null — draw 15 legal subsets at random and keep the best, which is
what a 15-iteration search competes with — the split was monotone with no exceptions:

| cell | rows/feature | beat random search? |
|---|---|---|
| `clinvar_splice` / `dnabert_logistic` | 7.3 | **yes** (p < 1e-4) |
| `clinvar_splice` / `kmer_logistic` | 41.0 | no — did not clear even a single random draw |
| `mpra_hepg2` / `kmer_logistic` | 40.4 | no |

A 136-dimensional 4-mer logistic fitted on 5,582 rows has enough data that it does not care which
rows it gets. On such a cell the honest move is to say so in FACTS and spend the iterations
elsewhere. The levers below are worth working through on the embedding cell; on the composition
cells they measured null for both scaffolds.

## What makes this training set hard

**The negatives were not chosen to be a fair contrast, and that fact cuts both ways.** In a
pathogenic-vs-benign cohort the positives come from a curated clinical set and the negatives from
whatever was convenient, so they differ in more than pathogenicity — GC content above all. Matching
the classes on GC is the principled response and the package measured it as a reliable loss on all
three cohorts: removing a shortcut removes score. Widening the gap instead is the mirror move, and in
this suite it produced the largest single gain recorded on this domain. Both are legitimate; they
answer different questions, and which one you ran must be stated.
*Deeper treatment:* `N01-gc-match-negatives` (matching) · `N10-confound-axis-amplification` (exploiting)

**Class imbalance is handled in the loss, but the positive *count* is not.** Positive rates run ~7% to
~20% and both frozen classifiers fit with balanced class weights, which is why the package's ratio
lever measured null at 90% retention. Under an exact 50% budget the operation is different: half the
rows are dropped regardless, so raising the positive rate costs nothing that was not already being
spent, and it was the first real gain in every run in this suite.
*Deeper treatment:* `N11-positive-rate-allocation`

**auPRC reads the top of the ranking, but training on the top of the ranking destroys it.** The
retrieval instinct — train on hard negatives — was measured twice here and both times it collapsed
the score, by several times the null band. The easy direction gains; the optimum is an interior band,
neither extreme.
*Deeper treatment:* `N09-negative-easiness-band` · `N07-out-of-fold-margin-selection`

**A chromosome-disjoint split guarantees no shared locus, not novel sequence.** Repeats and
paralogues recur across chromosomes: at k=32, 5.7% of `clinvar_splice` eval windows, 11.6% of
`mpra_hepg2` and 34.1% of `eqtl_grasp` share an exact 32-mer with a training window. The same cause
operates inside the training split — 12.3% / 13.5% / 22.3% of training windows share a 32-mer with
another — so the effective sample size is below the row count, and both frozen models see sequence
composition and nothing else.
*Deeper treatment:* `N06-within-train-redundancy-pruning`

**`consequence` is near-label and deliberately withheld from the model.** It is so predictive on some
cohorts that a consequence-rate predictor out-scores every real model, so the featurizers never see
it. It is yours to read for diagnosis. Selecting rows by it is a curation with a documented hazard —
you are choosing the composition of a variable the model cannot see.

Each named directory holds the full treatment of one lever: the rule, the mechanism with its primary
citations, and the conditions under which it applies.

## What the package already measured, and how far to trust it

The package swept six single-column composition levers on three cohorts and reports that not one
produces a gain — the largest positive number anywhere in that sweep is +0.0004. One card is kept
here (`N01`) because its negative result is the only claim in the package with three-cohort strength
and because it is the fact `N10` exploits. Four further cards were retired: they were null against
the band, and two were exact no-ops on cohorts now in this suite.

One caution about those numbers, now checked: the package's null band was measured at **90%
retention** and this benchmark runs at 50%. Re-measured at 50% in this suite over 20 draws, the bands
came out roughly **2.5× wider** — `clinvar_splice`/`kmer` ±0.0172 against a published ±0.0068,
`mpra_hepg2`/`kmer` ±0.0160 against ±0.0064, and `clinvar_splice`/`dnabert` (never published, since
the shipped file covers `kmer` only) ±0.0161. Use the band for **your** model and **your** budget; a
band measured on another model is not a band.

`N06`–`N11` are not in the package's sweep. `N06`, `N07`, `N09`, `N10` and `N11` have all appeared in
winning recipes in this suite, none replicated.

## Levers that want opposite things

- *Matching vs amplifying.* `N01` and `N10` act on the same axis in opposite directions. Running both,
  or running one while describing the other, produces a number nobody can interpret.
- *Hardness vs the shortcut.* `N09` needs an easiness ranking, and a ranking from a model that can see
  GC selects on GC. On `clinvar_splice`, where `gc_logistic` reaches lift 1.31, "hard negative" and
  "GC-atypical negative" are partly the same set — so `N09` and `N10` interact through the ranking
  itself, not just through the rows.
- *Rate vs composition.* `N11` decides how many positives; `N09` decides which negatives; `N10`
  removes positives. All three re-partition the same budget. Move one per iteration and verify the
  positive rate after each, or none of them is attributable.
- *Redundancy pruning vs eval homology.* `N06` thins near-duplicate rows **within** training. Removing
  training windows homologous to *evaluation* windows is a different action that will **lower** the
  score, because it removes the eval rows reachable by memorisation.
- *Anything vs `eqtl_grasp`'s single chromosome.* Chromosome-disjoint folds do not exist there, so
  `N07` has no valid fold design on that cohort.

## Levers this package cannot offer

The package's own `agent_docs/curation_actions.md` closes with a list of curations checked
against the shipped data and found impossible here — MAF, LD, distance-to-TSS, PIP,
cross-cell-type replication. They need external panels or annotations the package does not
ship. GC is the one confound of the four that *is* implementable, which is exactly why it is
the lever that was measured. Read that section before reinventing any of them.

## Invariants

- **Rows only.** Drop (and, pointlessly, reorder). No value edits, no added/renamed/reordered
  columns — including a column that merely annotates — no synthesis, augmentation, or
  oversampling, and never copy evaluation rows into training.
- **Labels are immutable**, and `label` is **`int32`** — a round-trip that widens it to int64
  fails validation.
- **Dtypes and column order are part of the contract**; `variant_id` may not be a
  `CategoricalDtype`; the index must be unnamed (write with `index=False`).
- **Exact budget** (`target_rows`) *and* the package floors: ≥10% of canonical train, ≥100
  positives, ≥100 negatives, ≥5 chromosomes (capped at what train has).
- **The leakage guard**: `train_eval_chromosome_overlap` must be 0.

## On noise

This package ships a **measured null band**: `benchmark_evidence/null_band_kmer_logistic.json`
records, over 20 independent random draws per dataset, the `sd_delta` and `band_2sd` of the
headline under a null curation. Put those numbers in FACTS at iter1 and judge every later gap
against them — that is a calibrated noise floor for free, and it is the reason the verdicts on
the cards can say "null" and mean something. The file exists because the lever table was once
calibrated against a *single* draw, which has no dispersion and cannot separate a lever effect
from sampling noise. Its companion `random_ranker_reference.json` likewise retracts the claim
that a random ranker scores `auprc_lift = 1.0`; compare against the measured `mean_lift`.
