# Lever A4 — Calibration-aware curation & the rejection operating point
## One-line decision
Use this lever on every iteration of the open-set task, and as a side-effect check on every capping or cell-removal lever anywhere. **Calibration** means: among predictions made at confidence 0.8, about 80% are correct. The rejection threshold is FROZEN — do not tune it.

## Lever metadata
- **Group**: A — Label & target integrity
- **Strength**: Core (open-set only)
- **Acts on**: the frozen task config — `rejection_threshold` (0.70 on `pbmc_open_set`, 0.0 elsewhere), `minimum_coverage` (0.50 open-set, 0.95 elsewhere), `development_metric`, `headline_metric`, and the guard metric (`known_call_rate` open-set, `coverage` elsewhere); the result JSON's `calibration` block; internal cross-validation on training rows only.
- **Evidence quality**: the calibration phenomena are demonstrated (Guo et al. established systematic over-confidence and ECE as the measurement; degradation under shift is robustly reproduced), but the curation response is not — no published result shows that curating the training set improves calibration on a shifted query domain. Post-hoc recalibration is out of scope because the model is frozen; do not claim a calibration improvement you have not measured.

## What the agent does
Treats the *shape of the confidence distribution* as a curated quantity, not a byproduct. Concretely: (a) measures known-class confidence by internal cross-validation on training rows only, per class and per source; (b) reports `expected_calibration_error` (and, on the open set, `expected_calibration_error_accepted` and `known_posterior_ece`), NLL, and Brier alongside macro F1 on every iteration; (c) checks, before adopting any other lever, what that lever does to the fraction of cells that would fall below the frozen 0.70 threshold; (d) enforces the **known-call rate** guard — the fraction of ground-truth *known* cells not rejected — which is what blocks the degenerate "reject everything" solution. The threshold itself is frozen; a non-canonical value marks the run non-comparable and is forbidden on final test.

## The biology, explained
Nothing biological is being changed here, but the biology explains *why* confidence is unstable. Class posteriors are estimated on a reference domain and applied to a query domain that differs in depth, chemistry, and captured-gene composition (§B6, §D16). Under that shift, a linear model's decision values drift systematically: cells from a shallower query domain have smaller-magnitude feature vectors and therefore decision values compressed toward zero, which mechanically lowers max-softmax confidence for *all* query cells regardless of whether they are known or unknown. The rejection threshold is an absolute number on that compressed scale.

## Why it improves the training data / prediction
Two mechanisms. First, **class balance moves the intercept**: the frozen `svm` and `logistic` models use `class_weight="balanced"`, so changing per-class training counts changes the effective prior, which moves every posterior and hence the rejection rate — a class-capping decision made for macro-F1 reasons (§B7) is simultaneously a rejection-threshold decision, and this coupling is invisible unless you measure it. Second, **removing hard cells sharpens posteriors**: any curation that deletes boundary cells (§A2, §D13) makes the training problem more separable, pushes confidences toward 1, and lowers the rejection rate — which raises `known_call_rate` and simultaneously destroys the rejector's ability to flag anything (§A3). **Evidence strength: the calibration phenomena are demonstrated; the curation response is not.** Guo et al. demonstrated systematic over-confidence and established ECE as the measurement; degradation of calibration under distribution shift is a robust, repeatedly reproduced finding. Abdelaal's fixed 0.7 threshold is a benchmark convention, not an optimum. What is **not** established anywhere is that curating the training set improves calibration on a shifted query domain — post-hoc recalibration (temperature scaling) is the demonstrated remedy, and it is out of scope here because the model is frozen. So: use this lever as an instrument that keeps you honest about side effects, report the numbers, and do not claim a calibration improvement you have not measured on validation.

## Use when
- Every iteration on the open-set task.
- As a side-effect check on every capping or cell-removal lever anywhere.

## Do not use when / cautions
- **Revert if** the guard fails, or confidence sharpens in a way you did not predict.
- On an open-set run the headline `expected_calibration_error` is **not** a pure calibration number — every rejected cell is scored as an incorrect call at confidence `1 − known_confidence`, so the statistic is monotone in the rejection rate. Compare `expected_calibration_error_accepted` and `known_posterior_ece` instead. The threshold is frozen; a non-canonical value marks the run non-comparable and is forbidden with `--final`. Post-hoc recalibration is out of scope (frozen model) — do not claim a calibration improvement you have not measured.


## Applies to (per dataset)
- **`pancreas_crosstech`** — closed-set, threshold 0.0, so nothing is rejected and `coverage` is 1.0; ECE/NLL/Brier are still reported and are still the earliest warning that a curation has made the model over-confident on a domain it will not transfer to. `minimum_coverage` is 0.95. Read them as a *pair* with macro F1: a curation that leaves macro F1 flat and ECE materially worse has made the reference less like the query, and that usually shows up in the score one iteration later.
- **`pbmc_crossprotocol`** — closed-set, threshold 0.0, `coverage` 1.0, `minimum_coverage` 0.95; same discipline as `pancreas_crosstech` — ECE/NLL/Brier reported and read as a pair with macro F1.
- **`pbmc_open_set`** — the only dataset where the threshold is live (`rejection_threshold = 0.70`, `minimum_coverage = 0.50`, headline `open_macro_f1`, development metric `known_macro_f1`). `svm` wraps `LinearSVC` in a sigmoid `CalibratedClassifierCV` fitted **inside** the training rows, so how many cells the smallest class retains changes what a confidence *means*. Read `models/linear.py` rather than assuming: the fold count is `max(2, min(3, smallest_class))` and calibration is enabled at `smallest_class ≥ 2`, so 3+ cells gives the declared 3 folds, exactly 2 cells *degrades* to 2 folds, and only a 1-cell class falls back to an uncalibrated softmax over decision values. The degradation is not hidden — `model_parameters.calibration_folds_effective` records the fold count actually used and `model_parameters.confidence` names the fallback when it fires — but it is easy to miss, because the run-level `confidence_semantics` string is fixed per model and does *not* change. In any case the task contract's three-cell floor (§B8) puts both degraded states out of reach of legal curation. It is reachable through the runner's diagnostic `--max-train-cells`, which is one more reason a subsampled run is not comparable to a full one. The frozen default model here is `logistic`, not `svm`.

## Procedure
1. On every iteration, measure known-class confidence by internal cross-validation on training rows only, per class and per source.
2. Report `expected_calibration_error` (plus `expected_calibration_error_accepted` and `known_posterior_ece` on the open set), NLL, and Brier alongside macro F1.
3. Before adopting any other lever, check what it does to the fraction of cells that would fall below the frozen 0.70 threshold.
4. Enforce the known-call-rate guard (open-set) / coverage guard (closed-set); never alter the frozen threshold.
5. Adopt only if the development metric improves and calibration does not degrade on the comparable statistics.

## Validation checks
- **Keep if** the development metric improves and calibration does not degrade **on the comparable statistics**.
- **Revert if** the guard fails, or confidence sharpens in a way you did not predict.

## Failure modes
On an open-set run the headline `expected_calibration_error` is **not** a pure calibration number — every rejected cell is scored as an incorrect call at confidence `1 − known_confidence`, so the statistic is monotone in the rejection rate. Compare `expected_calibration_error_accepted` and `known_posterior_ece` instead (`metrics/calibration.py` computes both for exactly this reason). Two couplings are easy to miss: `svm` and `logistic` are fitted with `class_weight="balanced"`, so a class-capping decision made for macro-F1 reasons (§B7) simultaneously moves every posterior and hence the rejection rate; and deleting hard boundary cells (§A2, §D13) sharpens posteriors, raising `known_call_rate` while destroying the rejector's ability to flag anything (§A3). Post-hoc recalibration, the demonstrated remedy for shift-induced miscalibration, is out of scope because the model is frozen — do not claim a calibration improvement you have not measured.

## Evidence / sources
- Guo C, Pleiss G, Sun Y, Weinberger KQ 2017, *On Calibration of Modern Neural Networks*, **ICML** (PMLR 70:1321–1330). https://arxiv.org/abs/1706.04599 (over-confidence; ECE with equal-width binning, the convention `metrics/calibration.py` implements).
- Abdelaal T, et al. 2019, **Genome Biology** 20:194. https://doi.org/10.1186/s13059-019-1795-z (the 0.7 posterior threshold adopted as this package's frozen operating point).
- Hendrycks D & Gimpel K 2017, **ICLR**. https://arxiv.org/abs/1610.02136
