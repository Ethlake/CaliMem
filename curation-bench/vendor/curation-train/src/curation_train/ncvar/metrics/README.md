# Metrics — the frozen scorer

`metrics/classification.py` is the only place in the package that reads an evaluation label. Models
receive a `VariantInput`, which has no field that could hold a label (`models/base.py`). The boundary
is structural, not a convention anyone has to remember.

`METRICS_VERSION = "1.0.0"` is stamped into every result. Any change to a metric definition bumps it,
and results carrying different versions are not comparable.

## Headline: auPRC — and why auROC is not

These labels are imbalanced: 20.4% positive on `clinvar_splice`, 7.5% on `eqtl_grasp`, 6.9% on
`mpra_hepg2`. That single fact decides the metric.

**auROC's baseline is 0.5 whatever the class balance**, which makes it look stable and comparable
when it is neither. On a 7%-positive cohort a model can post a respectable auROC while nearly every
variant it ranks highest is a negative, because auROC averages over thresholds nobody would use.
auPRC (average precision) weights the top of the ranking, which is the only part a variant
prioritisation pipeline ever consumes.

**The cost of that choice, stated rather than hidden: auPRC's baseline is the positive rate, not
0.5.** A random ranker scores ≈0.069 on `mpra_hepg2` and ≈0.204 on `clinvar_splice`. So raw auPRC is
**not comparable across these three datasets**, and it is not comparable to zero either.

Every result therefore carries three numbers together:

```
auprc            average precision on the evaluation cohort
auprc_baseline   the cohort's positive rate
auprc_lift       auprc / auprc_baseline
```

**`auprc_lift` is the cross-dataset quantity.** Reporting raw auPRC across these three datasets
would be a category error.

### A random ranker does NOT score 1.0 — and this doc used to say it did

Earlier versions stated that `auprc_lift` is "1.0 for a random ranker on every dataset", and cited a
single random draw (auPRC 0.0700 against a 0.0695 baseline, lift 1.007) as verification. **That claim
is false, and the check could not have established it.** Average precision under a random ranking has
expectation strictly *above* the positive rate in finite samples; the excess grows as the cohort
shrinks and as the positive rate falls. And one draw carries no dispersion — the sd of the lift on
that cohort is ≈0.10, so 1.007 was consistent with anything from ≈0.85 to ≈1.25.

Measured over **2,000 random rankings per shipped cohort**
([`benchmark_evidence/random_ranker_reference.json`](../benchmark_evidence/random_ranker_reference.json),
regenerate with [`measure_reference_bands.py`](../measure_reference_bands.py)):

| cohort | n | positives | **true random lift** | sd | 2-sd band |
|---|---:|---:|---:|---:|---|
| `clinvar_splice` / val | 2,054 | 414 | **1.013** | 0.045 | 0.92 – 1.10 |
| `clinvar_splice` / test | 1,783 | 364 | **1.017** | 0.050 | 0.92 – 1.12 |
| `eqtl_grasp` / val | 1,784 | 92 | **1.073** | 0.137 | 0.80 – 1.35 |
| `eqtl_grasp` / test | 1,785 | 55 | **1.120** | 0.216 | 0.69 – 1.55 |
| `mpra_hepg2` / val | 2,147 | 141 | **1.047** | 0.098 | 0.85 – 1.24 |
| `mpra_hepg2` / test | 1,877 | 117 | **1.060** | 0.114 | 0.83 – 1.29 |

**Compare a model against the number in that table, not against 1.0**, and treat a lift inside the
2-sd band as indistinguishable from random ranking. This matters for reading the leaderboard: a lift
of 1.09 on `clinvar_splice` is 1.7 sd from random, not "9% better than random", and on `eqtl_grasp`
anything below ≈1.35 on validation is inside the noise. `auprc_lift` itself is unchanged — it is
still auPRC ÷ positive rate — so every committed result stays valid; what changed is the reference
you read it against.

## The scored panel

Each metric carries a **commonality rank** recording how widely the field reports it, machine-readable
in `metrics.classification.METRIC_COMMONALITY`.

| metric | rank | who establishes / reports it | direction |
|---|:--:|---|:--:|
| `auprc` | **R1** | the standard headline for imbalanced variant prioritisation; BEND reports it for its variant-effect tasks | ↑ |
| `auprc_lift` | **R3** | not a field metric — it exists because auPRC is not comparable across datasets of differing balance, and this package ships three that differ by 3× | ↑ |
| `auroc` | **R1** | reported by essentially every non-coding variant paper (DeepSEA, CADD, Enformer, GPN-MSA) | ↑ |
| `precision_at_100` | **R2** | precision among the 100 top-ranked variants; what a prioritisation pipeline consumes when picking follow-ups | ↑ |
| `recall_at_10pct` | **R2** | fraction of true positives recovered in the top decile; the recall-side counterpart in fine-mapping evaluations | ↑ |
| `mcc` | **R2** | robust to class skew; reported alongside auROC in clinical variant classification | ↑ |
| `brier` | **R3** | calibration diagnostic, not a ranking metric | ↓ |

Rank scale: **R1** universal · **R2** field standard · **R3** occasional, or specific to this package.

### Implementation notes that change numbers

**`mcc`** needs a hard call. The threshold is the score's own `(1 − positive_rate)` quantile, so the
model predicts as many positives as the cohort actually contains. Thresholding at 0.5 would instead
measure calibration, which `brier` already reports separately, and would collapse to zero for any
model whose scores never cross 0.5 — which is the normal case on a 7%-positive label.

**`precision_at_100`** uses `k = min(100, n_eval)`. **`recall_at_10pct`** uses the top
`round(0.10 · n_eval)`. Both break ties by `mergesort` (stable), so they depend on input row order
when scores tie; `run_baseline.py` sorts both cohorts by `variant_id` before scoring, so the input
order is canonical and two curations differing only in row order score identically.

## Guards

Guards are **not** field metrics and must not be judged on how commonly they are reported. They exist
because this benchmark lets an agent vary the training data.

| field | meaning |
|---|---|
| `constant_prediction` | the score vector has standard deviation ≤ 1e−12 |
| `prediction_std` | that standard deviation, so a near-collapse is visible before it is a full one |
| `n_nonfinite_predictions` / `predictions_all_finite` | NaN/Inf count from a diverged fit |
| `single_class_cohort` | the evaluation cohort has only one label value |
| `score_valid` | false if any of the above fired |
| `invalid_reason` | which one, in words |

**`constant_prediction` is the load-bearing one.** A ranking metric on a constant score is
undefined — every ordering is equally consistent with the data, so the value would be decided by
tie-breaking inside the sort. Without the guard the `prior` control would report an arbitrary number,
and a head that collapsed to the majority class would read as "a weak model" rather than "no model at
all". This is a live risk here, not a theoretical one: on a 7%-positive label the cheapest thing an
optimiser can do is predict the majority class everywhere, which is why `seq_cnn` carries a positive
class weight and `dnabert_logistic` uses `class_weight="balanced"`.

When a guard fires, **every** scored metric serializes to `null` and `score_valid` is false. It does
not report the subset that happens to remain computable on a degenerate score, because those are
exactly the ones that look good on degeneracy.

Two consequences worth stating plainly:

- The `prior` control reports `null` on every dataset. **That is correct behaviour**, not a broken
  model. It returns a constant by construction and has no rank order.
- `score_valid: false` is a legitimate outcome for a *real* model too. A test asserting `score_valid`
  is always true is asserting that the guards never work.

## What the runner adds

Beyond the panel, `run_baseline.py` records one further check specific to this task:

```
train_eval_chromosome_overlap    MUST be 0
```

The split is chromosome-disjoint so a model cannot memorise a locus. That is verified for the
canonical file by `python -m data.validate`, and **re-derived per run from the rows actually
fitted** — because a curated artifact is agent-supplied and the property has to hold for *it*. A
non-zero value forces `benchmark_comparable: false`.

`benchmark_comparable` is false when any of these hold: the score is invalid, the model is a
diagnostic (`prior`, `gc_logistic`), `--device cuda` was used, `--seed` differed from the frozen
seed, the canonical file's SHA-256 does not match `data/manifest.json`, or train and eval share a
chromosome.

## Reading a leaderboard

Report `auprc` **with** `auprc_baseline` and the dataset name, or report `auprc_lift`. A bare auPRC
across datasets of different balance is not interpretable.

Then compare against two things, not one:

1. the **null-curation band** in `models/README.md` — a gain smaller than it is what deleting rows at
   random gives you;
2. **`gc_logistic`** — how much of *this dataset* is reachable from base composition alone. On
   `clinvar_splice` it reaches auPRC 0.265 against a 0.204 baseline, lift 1.31, before any model has
   looked at a motif. Any richer model scoring near that has not necessarily learned anything more.
   Note it is a dataset diagnostic and barely moves under curation: with one feature the ranking
   depends only on the sign of its coefficient, so it takes two possible values, not a spectrum.
