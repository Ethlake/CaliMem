# Lever 5 — Batch-size balancing and downsampling  (Core)

## One-line decision
Use this lever when one batch supplies most training cells and therefore dominates centroids, PCs, or minibatches — deterministically downsample only the dominant batch(es) toward the others. Under the inductive contract this is a **balance** lever, not a **shrinkage** lever: retain every canonical batch, never oversample by duplicating cells, and never take a batch below its estimability floor.

## Lever metadata
- **Group**: B — Batch and sample composition
- **Strength**: Core
- **Acts on**: cells per batch, `(batch, cell_type)` composition, effective sample size, and a retention curve before choosing any cap (train only); removes training cells only (row-drop) — no matrix rewrite, no oversampling, no relabeling
- **Evidence quality**: mechanism-grounded, optimum-unmeasured (composition sensitivity is part of scIB's task-level analysis and is a direct consequence of the estimators' definitions; the specific optimal balance is not published and must be found empirically, against `repeatability_band`)

## What the agent does
Deterministically downsamples over-represented training batches — preferably stratified within cell type or expression strata — so that no single batch dominates the estimated structure, while retaining every canonical batch and never oversampling by duplication. Concretely: downsample only dominant training batches, preferably within cell type or expression strata. **Under the inductive contract this is a *balance* lever, not a *shrinkage* lever** — removing reference cells removes the data every per-batch parameter is estimated from, so reduce the dominant batch toward the others rather than reducing everything.

## The biology, explained
All four correctors estimate structure from cells, so a batch with more cells has more influence: it moves the PCA covariance, it captures more of Harmony's soft-cluster mass, it dominates ComBat's pooled variance, and it supplies more minibatches to the neural encoders (and more mass to the MMD penalty's per-batch distributions). The goal is not equal counts — a tiny batch given equal geometric weight is its own pathology — but preventing redundant cells from one batch from swamping the shared structure the method must find.

## Why it improves the training data / prediction
Under the old transductive contract, downsampling was close to free: the evaluation cells were in the fit anyway. It is **not** free now. Removing reference cells removes the data every per-batch parameter is estimated from, and the measured penalty is severe: shrinking the pancreas reference to 1% costs `combat` about -0.08 and `harmony` about -0.20 overall (`run_baseline.py`). So this lever is now a *balance* lever, not a *shrinkage* lever: reduce the dominant batch toward the others, do not reduce everything. Generate a retention curve before choosing a cap, and never take a batch below its estimability floor — `min_cells_per_batch` is 10, but 10 cells is nowhere near enough for ComBat's empirical Bayes to estimate a per-gene variance, and a one-cell batch makes the implementation fall back to `delta = 1` outright. **Evidence strength:** composition sensitivity is part of scIB's task-level analysis and is a direct consequence of the estimators' definitions; the specific optimal balance is not published and must be found empirically, against `repeatability_band`.

## Use when
- One batch supplies most training cells and therefore dominates centroids, PCs, or minibatches.
- A dominant batch is a single, highly redundant library rather than a genuinely diverse source.

## Do not use when / cautions
- Naive equal totals give a tiny, low-diversity batch the same geometric influence as a rich batch; and aggressive shrinkage measurably costs the correctors (about **-0.08 for `combat`** and -0.20 for `harmony` at 1% retention on pancreas/val, while it *raises* the `pca` control — which is why `pca` is not a curation target).
- Revert if equalizing totals destroys within-batch diversity or raises sampling variance materially.
- Never oversample by duplicating cells; retain every canonical batch; never take a batch below its estimability floor.

## Applies to (per dataset)
- **pancreas** — `inDrop3` (3,605 cells overall) vs `fluidigmc1` (638): 5.7x. Downsampling `inDrop3` is plausible; downsampling `smarter` is not, because it is the only source of one geometry and already contributes only four cell types.
- **lung** — `4` (3,763) vs `3` (462): 8.1x, but batch size is *not* the dominant imbalance here — protocol is (12 batches vs 4). Balancing batch totals without looking at `protocol` leaves the real asymmetry untouched; see lever 6.
- **immune** — `10X` (10,727) vs `Villani` (1,022): 10.5x, and `10X` alone is 32% of the atlas. It is also a single 10x v3 library, so its cells are highly redundant — the best candidate for downsampling in the whole package.
- **All three** — diagnose imbalance at the `(batch, cell_type)` level, not just the batch marginal; check `train_retention` in the runner JSON and keep it comfortably above `min_train_fraction`.

## Procedure
1. On the **TRAIN split only**, tabulate cells per batch and the `(batch, cell_type)` composition; compute effective sample size and generate a retention curve before choosing any cap.
2. Identify the dominant batch(es); confirm the excess is redundancy (e.g. a single library) rather than genuine within-batch diversity.
3. Deterministically downsample only the dominant batch(es), preferably stratified within cell type or expression strata; retain every canonical batch and never oversample by duplication.
4. Never take a batch below its estimability floor: `min_cells_per_batch` is 10, but 10 cells is nowhere near enough for ComBat's empirical Bayes, and a one-cell batch forces the silent `delta = 1` fallback.
5. Check `train_retention` stays comfortably above `min_train_fraction`; A/B against the uncurated reference at matched model/layer/seed and keep only if the gain exceeds `repeatability_band`.

## Validation checks
- **Keep if:** batch score improves without losing rare types, anchor coverage, or biological conservation.
- **Revert if:** equalizing totals destroys within-batch diversity or raises sampling variance materially.
- Confirm every floor in `configs/datasets.json` `curated_artifact` is met with real margin (≥25% retained, ≥10 cells/batch, ≥5 cells/cell_type).

## Failure modes
- Naive equal totals give a tiny, low-diversity batch the same geometric influence as a rich batch; and aggressive shrinkage measurably costs the correctors (about **-0.08 for `combat`** and -0.20 for `harmony` at 1% retention on pancreas/val, while it *raises* the `pca` control — which is why `pca` is not a curation target).

## Evidence / sources
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8.
- Johnson, Li & Rabinovic, *Biostatistics* 8:118-127, 2007, https://doi.org/10.1093/biostatistics/kxj037 (ComBat's per-batch location/scale parameters and their empirical-Bayes shrinkage - the reason per-batch cell count matters).
- Korsunsky et al., *Nat Methods* 16:1289-1296, 2019, https://doi.org/10.1038/s41592-019-0619-0 (Harmony's ridge design over batch indicators).
