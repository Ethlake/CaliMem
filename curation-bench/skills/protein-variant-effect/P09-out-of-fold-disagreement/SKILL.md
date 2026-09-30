# Lever P09 — Out-of-fold disagreement selection (position-disjoint folds)

## One-line decision
Use this lever when you want a row ranking that is not a threshold on a shipped column — fit the frozen recipe on **position-disjoint** folds of training, score every training row by how badly the held-out fold predicted it, then decide which end of that ranking the budget is spent on.

## Lever metadata
- **Group**: P09–P13 — Model-conditioned and multi-column selection (**not in the package's sweep**)
- **Evidence strength (as measured by the package)**: moderate (established method, untested on these cohorts)
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: Cross-validated residual scoring is standard practice for finding examples a model cannot explain, and the position-disjoint fold design is forced by this task's split rather than chosen. What is **not** established is which end of the residual ranking helps here: a row the rest of training cannot predict is either mismeasured or the sole carrier of an effect, and those two cases want opposite treatment. Treat the direction as the thing to measure.

## What the agent does
Partitions training **positions** into K folds, fits the frozen recipe on K-1 folds and predicts the held-out fold, and forms a per-row residual under that out-of-fold prediction. Rows are then ranked and the budget is spent on the low-residual end, the high-residual end, or a stratified mixture. Everything is a row selection; no value is edited.

## The mechanism, explained
The package names measurement-error filtering as the best-supported quality filter in the DMS literature and shows it is unimplementable here — ProteinGym's harmonized files carry no read counts, no replicates and no standard errors. §P06 tried to proxy it with within-position dispersion and measured negative on 7 of 8 cells, because dispersion measures biology (a functionally important residue is *supposed* to deviate from its position's median) rather than error.

An out-of-fold residual measures a third thing again: not *is this measurement wrong* and not *is this residue important*, but **is this row consistent with what the rest of the training set implies under the regime the model will be scored in**. That last clause is the whole design. The folds must be **position-disjoint**, because the evaluation is. A random-row fold lets a variant be predicted from other substitutions at its own position — interpolation the real eval never gets to do — so a residual computed that way measures the wrong task and will not transfer.

## Why it improves the training data / prediction
Under a fixed budget every kept row displaces another, and the shipped levers all make that trade using a single shipped column. This one makes it in the model's own currency, under the extrapolation regime that is actually scored. High-residual rows are the ones the remainder of training fails to explain: dropping them buys a training set that is internally coherent across positions, at the cost of whatever unique signal they carried; keeping them buys coverage of hard-to-reach effects at the cost of fitting noise. Because those are opposite, this is a genuine fork — testing one end is informative about the other, which is worth more per iteration than a lever whose only outcome is null.

## Use when
- The random baseline is still the incumbent and you want a ranking that is not a label threshold.
- A label-axis lever (§P01, §P11) has been settled and the open question is *which* rows fill the budget.
- You are on `esm2_ridge` or `esm2_mlp`, where the fit is sensitive to which rows it gets (see the capacity gate at the top of `_index/SKILL.md`).

## Do not use when / cautions
- **Position-disjoint folds are not optional.** Random-row folds silently convert the score into a measurement of interpolation; the number will look fine and will not transfer.
- An in-sample residual ranks rows by how well the model already fits them, which is circular. Compute it out-of-fold or do not compute it.
- Do not read "high residual" as "mismeasured". That is a claim this data cannot support, and it is §P06's question with §P06's negative result attached.
- The residual is label-derived. Using it to choose training rows is legitimate; say in the calibration file that you did.
- On `seq_cnn` the reseeding band is ±0.087 on `blat_ecolx` — larger than almost any curation effect. A ranking is not worth computing on a model that noisy.
- One global threshold hands most of the cuts to whichever score region has the widest residuals. Rank within a stratum.

## Procedure
1. Partition training **positions** (not rows) into K folds; K=5 is a reasonable default and keeps ≥30 positions per fit on all four cohorts.
2. For each fold, fit the frozen recipe on the other folds' rows and predict this fold's rows.
3. Form the per-row residual — `|actual - predicted|` for a magnitude ranking, or the signed residual if you want to test asymmetric trimming.
4. Rank **within score deciles or position bands** so one region does not absorb every cut.
5. Spend the budget on one end; record which end and the fraction kept, so the opposite end is available as a distinct probe.

## Validation checks
- Exact row count; ≥25% retention, ≥30 distinct positions and ≥10 distinct substituted amino acids all hold after the cut.
- The out-of-fold predictions are non-degenerate — a near-constant OOF prediction means the folds were too small to fit, not that the rows are bad.
- `eval_positions_seen_in_train` is still 0.
- The residual distribution you cut on is reported in the row's notes, not just the threshold.

## Failure modes
- Random folds instead of position-disjoint folds — the most likely error and the one that produces a plausible, untransferable number.
- Fitting the OOF model with a different recipe than the frozen one; the ranking then describes a model that is not being scored.
- Treating the ranking as a filter to apply rather than a fork to test, and so learning nothing when it comes back null.

## Evidence / sources
Method: standard cross-validated residual analysis; the fold design is dictated by this package's `fold_modulo_5` / position-disjoint split scheme (`configs/datasets.json`). Motivation and the unavailability of true measurement-error columns: the package's `agent_docs/curation_actions.md`, §*Levers this package cannot offer*, verified by the authors against the shipped ProteinGym archive.
