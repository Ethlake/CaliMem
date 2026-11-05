# Lever B8 — Minimum-support floors (class × source)  (Core)

## One-line decision
Use this lever **always**, as a constraint attached to every other cell-removing lever — declared *before* the filter runs, not discovered afterwards: declare per-class and per-`(class, source)` floors that no filter may breach, and enforce them as a hard constraint on every other lever's output. It improves nothing on its own; it converts the silent failure mode of every other lever into a loud one.

## Lever metadata
- **Group**: B — Domain / source composition
- **Strength**: Core
- **Acts on**: train-only counts per `cell_type`, per source group, and per `(cell_type, source)` cell; `data.curated.MIN_CELLS_PER_LABEL`
- **Evidence quality**: Core — a mechanical property of the metric and the frozen code, not an empirical claim (a class with no training cells scores a structural F1 of 0, costing a full 1/K of macro F1); the most reliable statement in the reference

## What the agent does
Declares, *before* any other lever runs, per-class and per-`(class × source)` floors that no filter may breach, and enforces them as a hard constraint on every other lever's output. Declare a hard per-label floor (at least the validator's constant, and in practice much higher — three cells cannot support a class) and a per-`(class, source)` floor where the source axis exists. Apply every other lever *subject to* these floors, and report any stratum that was ineligible for the requested filter rather than forcing the filter through. This is a **constraint, not an improvement** — on its own it changes nothing; its value is that it converts the silent failure mode of every other lever into a loud one.

## The biology, explained
Nothing biological — this is a statistical guard. But the reason it is needed *is* biological: the classes that any filter removes first are the rare, fragile, low-RNA populations (mast cells, macrophages, epsilon cells, megakaryocytes), because those are exactly the cells with fewest counts, fewest genes, and most atypical profiles. A QC rule tuned on a global distribution is a rare-cell-type deletion rule.

## Why it improves the training data / prediction
Three concrete floors matter here. (1) **The task contract floor**, and it is *enforced*, not advisory: `data/curated.py` requires every canonical training label to retain `min(3, its canonical training count)` cells and raises otherwise, so three cells for every label in every shipped file (the smallest are 14 and 18) and "all of them" for a hypothetical 1- or 2-cell label. The reason is that a label with zero training cells disappears from the model's output space, is never predicted, and contributes a structural F1 of 0 to macro F1 — one class lost is 1/K of the headline gone. (2) **The calibration floor**: `svm` wraps `LinearSVC` in a sigmoid `CalibratedClassifierCV` whose fold count is `max(2, min(3, smallest_class))`, with calibration enabled at `smallest_class ≥ 2`. So a 2-cell class degrades to 2-fold calibration and a 1-cell class drops to an uncalibrated softmax over decision values — a change in the meaning of every confidence and every rejection in the run, reported in `model_parameters.calibration_folds_effective` and `model_parameters.confidence` (not in the run-level `confidence_semantics`, which is fixed per model). Floor (1) makes both states unreachable by legal curation; they are reachable through the diagnostic `--max-train-cells` flag, which is one of the reasons that flag marks a run non-comparable. (3) **The source floor**: a class that survives globally but loses an entire source becomes source-specific (§B5). Note the package builder applies its own version of this upstream — `pancreas_crosstech`'s scored label space is defined by "at least 10 training cells and at least 5 in each of val and test" (`uns['schema']['scored_label_rule']`), with the rejected labels and reasons recorded in `uns['schema']['excluded_labels']`. **Evidence strength: this is a mechanical property of the metric and the frozen code, not an empirical claim** — which makes it the most reliable statement in this document. There is no evidence needed for "a class with no training cells scores 0."

## Use when
- Always, as a constraint attached to every other cell-removing lever — declared *before* the filter runs, not discovered afterwards.

## Do not use when / cautions
- The floor is not symmetric across datasets. `pancreas_crosstech` already ships classes at 18 (`epsilon`), 25 (`mast`) and 55 (`macrophage`) training cells, and its smallest `(class, batch)` cell contains a **single** cell; `pbmc_open_set` ships `CD34+` at 14. So a 10%-per-stratum rule and a 10-cells-per-stratum rule are wildly different instruments, and a percentage rule that is harmless on `pbmc_crossprotocol` (smallest `(class, protocol)` cell: 108) deletes a class elsewhere.
- The validator's floor of 3 is a *contract* minimum that keeps the SVM's declared calibration setting feasible; it is not a statistically defensible training floor.
- **Revert if:** a score gain is accompanied by a class that survived only at the floor — that is a class the model can no longer learn, and the next iteration's metric will show it.


## Applies to (per dataset)
All three datasets, keyed on `obs['cell_type']` crossed with `obs['batch']` / `obs['protocol']` / `obs['study']`. Practical floors from the shipped files:
- **`pancreas_crosstech`** — `epsilon` (18 training cells), `mast` (25), `macrophage` (55), and `quiescent_stellate` (173) are the binding constraints, and a 5%-of-cells global filter that happens to concentrate on low-complexity cells can take `epsilon` below the 3-cell contract floor.
- **`pbmc_crossprotocol`** — `Megakaryocyte` (272 training cells split across two protocols) is the binding class.
- **`pbmc_open_set`** — `CD34+` (14 training cells) is the binding class by a wide margin — the next smallest known classes are `CD14+ Monocyte` and `Dendritic` at 151 each — and because `CD34+` is a haematopoietic progenitor that sits transcriptionally *between* the mature types, it is simultaneously the class most likely to be caught by any boundary-cell or doublet-proxy rule (§A2, §D14). Note how tight that last case is: 14 cells against a hard floor of 3 means a rule that removes 79% of `CD34+` still passes the validator and still destroys the class.

## Procedure
1. Declare a hard per-label floor (at least `data.curated.MIN_CELLS_PER_LABEL`, and in practice much higher — three cells cannot support a class) and a per-`(class, source)` floor where the source axis exists, *before* running any filter.
2. Apply every other lever *subject to* these floors, computed on train-only counts per `cell_type`, per source group, and per `(cell_type, source)` cell.
3. Report any stratum that was ineligible for the requested filter rather than forcing the filter through; log per-class and per-source retained counts alongside the metric.

## Validation checks
- **Keep if:** the floors held and per-class/per-source retained counts are logged alongside the metric. This lever improves nothing on its own; it converts the silent failure mode of every other lever into a loud one.
- **Revert if:** a score gain is accompanied by a class that survived only at the floor — that is a class the model can no longer learn, and the next iteration's metric will show it.

## Failure modes
- The floor is not symmetric across datasets. `pancreas_crosstech` already ships classes at 18 (`epsilon`), 25 (`mast`) and 55 (`macrophage`) training cells, and its smallest `(class, batch)` cell contains a **single** cell; `pbmc_open_set` ships `CD34+` at 14. So a 10%-per-stratum rule and a 10-cells-per-stratum rule are wildly different instruments, and a percentage rule that is harmless on `pbmc_crossprotocol` (smallest `(class, protocol)` cell: 108) deletes a class elsewhere. The validator's floor of 3 is a *contract* minimum that keeps the SVM's declared calibration setting feasible; it is not a statistically defensible training floor.

## Evidence / sources
- [`task_reference.md`](task_reference.md) (the three-cell contract floor) and [`data/curated.py`](../data/curated.py) (the validator that enforces the row-wise contract); `models/linear.py` (the 3-fold calibration and its documented fallback).
- Abdelaal T, et al. 2019, **Genome Biology** 20:194. https://doi.org/10.1186/s13059-019-1795-z (per-class F1 reporting as the guard against exactly this failure).
