# Metrics — the frozen scorer

`metrics/regression.py` is the only place in the package that reads an evaluation label. Models receive a
`VariantInput`, which has no field that could hold a score (`models/base.py`). The boundary is structural,
not a convention anyone has to remember.

`METRICS_VERSION = "1.0.0"` is stamped into every result. Any change to a metric definition bumps it, and
results carrying different versions are not comparable.

## Headline: Spearman

```
spearman = Spearman rank correlation between predicted and measured DMS score
           on the evaluation cohort
```

This is what ProteinGym ranks on, and the reason is a property of the data rather than a convention. DMS
scores live on arbitrary per-assay scales — this package ships assays spanning −5.75 to 2.82 and −0.05 to
1.30 — and the assays compress non-linearly at the extremes, where a variant that is merely dead and one
that is very dead read almost the same. A rank statistic is the only thing that stays meaningful across
that, and the only thing comparable between two assays.

## The scored panel

Every metric carries a **commonality rank** recording how widely the field reports it, so a reader can
tell a statistic everyone reports from one that lives inside a single benchmark. Ranks are
machine-readable in `metrics.regression.METRIC_COMMONALITY` and are reproduced here.

| metric | rank | who establishes / reports it | direction |
|---|:--:|---|:--:|
| `spearman` | **R1** | headline of ProteinGym (Notin et al., NeurIPS 2023) and essentially every DMS variant-effect paper | ↑ |
| `ndcg` | **R2** | reported by ProteinGym; weights agreement at the top of the ranking, which is the part a protein engineer uses | ↑ |
| `top_decile_recall` | **R2** | ProteinGym's top-K recall; fraction of the truly best variants recovered in the predicted top decile | ↑ |
| `auc` | **R2** | ProteinGym reports AUC against the assay's own binarized label | ↑ |
| `mcc` | **R2** | reported alongside AUC by ProteinGym on the binarized label; thresholded at the prediction's own median, so its ceiling is cohort-dependent (0.43–0.99 here) — see below | ↑ |
| `pearson` | **R3** | common in general regression reporting; diagnostic here | ↑ |
| `rmse` | **R3** | common in general regression reporting; diagnostic here | ↓ |

Rank scale: **R1** universal · **R2** field standard (the reference benchmarks of *this* task) · **R3**
occasional — a minority of papers, or common in general ML but not here.

### Why `pearson` and `rmse` are diagnostics and not the headline

They measure the assay's scale as much as the model's quality. An assay whose scores are log-compressed
can have excellent rank agreement and mediocre RMSE, and RMSE is not comparable across the four datasets
at all because each has its own units. Both are reported because they are cheap and occasionally
diagnostic — a large Pearson/Spearman gap says the errors are concentrated at one end of the range — but
tuning against either is tuning against the assay.

### Implementation notes that change numbers

**`ndcg`** needs non-negative gains, and DMS scores routinely are not (`pten_human` runs to −5.75). The
gain vector is shifted by its own minimum, which is order-preserving, so the ranking NDCG measures is
unchanged. Ties are ordered by `mergesort`, which is *stable* — tied predictions keep their input order,
so NDCG is a function of input order when ties exist. That is made harmless upstream rather than here:
`run_baseline.py` sorts both the fitted and the evaluated rows by `variant_id` before scoring, so the
input order is canonical and two curations differing only in row order score identically.

**`top_decile_recall`** uses `k = round(0.10 * n_eval)`, floored at 1.

**`auc` and `mcc`** score against `DMS_score_bin`, ProteinGym's own per-assay binarization — this package
does not invent a cutoff. `mcc` needs a hard call, and thresholds the *prediction* at its own median;
that makes it a measure of ranking agreement in the middle of the distribution rather than of calibration.
If an evaluation cohort is single-class, both report `null` with
`binary_metrics_defined: false` and `binary_undefined_reason`, rather than a misleading 0.5.

**`mcc` cannot reach 1.0 here, and how far below 1.0 it is capped depends on the dataset.** The hard
call takes the top half of the predictions **by rank**, so exactly 50% of variants are called positive
whatever the cohort's true balance is. (It is by rank rather than by thresholding at the median value
because `p > median` selects *zero* rows whenever half or more of the predictions tie at the top,
which published `mcc` as exactly 0.0 for models that were not degenerate at all.) Where the true positive rate is far from 50%, a *perfect* ranker still
mismatches on the surplus. The ceiling is a property of the cohort, measured by scoring a perfect
ranker against its own labels:

| dataset (val) | positive rate | **max attainable `mcc`** | best shipped model | % of ceiling |
|---|---:|---:|---:|---:|
| `blat_ecolx` | 0.541 | **0.921** | 0.479 | 52% |
| `pten_human` | 0.792 | **0.513** | 0.294 | 57% |
| `tpmt_human` | 0.847 | **0.425** | 0.180 | 42% |
| `cp2c9_human` | 0.497 | **0.993** | 0.381 | 38% |

So `tpmt_human`'s 0.180 is 42% of what is achievable, not 18% of it, and `mcc` is **not** comparable
across these four datasets — the ceiling varies more than two-fold. Use `spearman` (the headline) for
cross-dataset comparison, and read `mcc` against the ceiling in this table. The earlier description of
`mcc` as "robust to class skew" was wrong in this construction: the median threshold makes it
*sensitive* to class skew, through the ceiling.

## Guards

Guards are **not** field metrics and must not be judged on how commonly they are reported. They exist
because this benchmark lets an agent vary the training data, so the headline can degenerate in ways an
ordinary benchmark never has to defend against.

| field | meaning |
|---|---|
| `constant_prediction` | the prediction vector has standard deviation ≤ 1e−12 |
| `prediction_std` | that standard deviation, so a near-collapse is visible before it is a full one |
| `n_nonfinite_predictions` / `predictions_all_finite` | NaN/Inf count from a diverged fit |
| `score_valid` | false if either of the above fired |
| `invalid_reason` | which one, in words |

**`constant_prediction` is the load-bearing one.** Spearman of a constant vector against anything is
undefined — scipy returns NaN. Without the guard the `mean` control would report `null` and be
indistinguishable from a crash. With it, the degenerate case is *named*.

When a guard fires, **every** scored metric serializes to `null` and `score_valid` is false. It does not
report the subset of metrics that happen to remain computable on a degenerate prediction, because those
are exactly the ones that look good on degeneracy.

Two consequences worth stating plainly:

- The `mean` control reports `null` on every dataset. **That is correct behaviour**, not a broken model.
  It is a constant by construction and has no rank order.
- `score_valid: false` is a legitimate outcome for a *real* model too — a head that collapses to the
  training mean is "no model at all", not "a model with a low score", and the guard is what tells those
  apart. A test that asserts `score_valid` is always true is asserting that the guards never work.

## What the runner adds

`run_baseline.py` wraps the panel with provenance and one further check specific to this task:

```
eval_positions_seen_in_train    MUST be 0
```

The benchmark's premise is that evaluation residue positions are disjoint from training positions. That
is verified at load time by `data/validate.py`, and re-verified per run against the rows actually fitted,
because a curated artifact is an agent-supplied input and the property has to hold for *it*, not just for
the canonical file. A non-zero value means the run is measuring interpolation and its score is not
comparable to anything else in the package.

Each result also carries `config_sha256` over `configs/` (documentation keys prefixed `_` are excluded, so
improving a comment does not invalidate every stored result), `metrics_version`, the canonical and curated
file hashes, package versions, seed, timings, and — for the neural models — a device fingerprint and the
enforced backend state.

## Reading a leaderboard

Report `spearman` with `n_eval`, `score_valid`, and the dataset name. A number without the dataset is
meaningless: the same model spans 0.19 to 0.43 across these four assays, a wider range than most curation
effects. Compare a curation against the **null-curation noise band** in `models/README.md` before calling
a change real; a gain smaller than the band is what you get from deleting rows at random.
