# Lever 4 — Scaling/clipping sensitivity and robust feature geometry  (Core)

## One-line decision
Use this lever when a handful of high-variance genes or extreme cells dominate PCA distances, or results are unstable to the frozen representation — run a train-only sensitivity analysis and convert it into a reproducible `var['curation_selected']` mask that excludes only demonstrably unstable features.

## Lever metadata
- **Group**: A — Representation and features
- **Strength**: Core
- **Acts on** (feature-mask lever — sets `var['curation_selected']`, drops no rows): **`var['train_mean']` and `var['train_variance']`, which already ship train-only** — per-gene variance and kurtosis, maximum absolute standardized values, component loadings, and batch-stratified sensitivity, all on train.
- **Evidence quality**: the scaling/clipping trade-off is quantified in scIB; the claim that a *stability-derived mask* improves this benchmark is untested. Preregister the mask size and cutoff rather than searching masks against validation.

## What the agent does
Runs a **train-only sensitivity analysis** — would the leading components change under z-scaling or value clipping? are the same few genes controlling the loadings? — and converts the answer into a reproducible `var['curation_selected']` mask that excludes only demonstrably unstable features. It does **not** rescale or clip anything: because the source matrices are immutable, the frozen recipe is a *centered, unscaled, unclipped* randomized PCA on the masked `X` (`models/_common.FrozenPCA`, always centered regardless of sparse/dense storage), and the artifact validator rejects any change to `X`. This is a **feature-mask lever: its only output is a boolean gene mask; it does not drop training cells and it does not modify `X`.** The mask spans the **full** gene axis, so it may reach outside the canonical HVG panel; the runner reports `feature_overlap_with_canonical_hvg`.

## The biology, explained
Standardizing every gene to unit variance gives low-variance noise the same nominal weight as stable, high-abundance signal; not standardizing lets a handful of very high-variance genes (`INS`/`GCG` on pancreas, `SFTPC` on lung, `HBB`/`LYZ` on immune) set the coordinate system. Clipping bounds outlier leverage but distorts relative distances. scIB observed that scaling *tends to improve batch removal at the expense of biological conservation* — i.e. it is a classic route to overcorrection, and here it would be an unlicensed change to the frozen recipe besides.

## Why it improves the training data / prediction
Only indirectly: as a diagnostic that tells you whether a gene's influence on the geometry is an artifact of a few extreme cells. **Do not search dozens of masks against validation** — that is method-hyperparameter search wearing a curation costume, and the `repeatability_band` will not protect you from it. Preregister the mask size and the cutoff, or derive them from a distributional knee or a robust statistic. **Evidence strength:** the scaling/clipping trade-off is quantified in scIB; the claim that a *stability-derived mask* improves this benchmark is untested. Confirm that the "outliers" you exclude are not the isolated labels or the trajectory extremes.

## Use when
- A handful of high-variance genes or extreme cells dominate PCA distances, or results are unstable to the frozen representation.

## Do not use when / cautions
- This is a feature-mask lever — do **not** rescale or clip `X` (the matrix is immutable); the only licensed output is a `var['curation_selected']` mask, and no rows are dropped.
- **Revert if** the mask is a hidden method-hyperparameter search or removes broad biological programs.
- Do not search dozens of masks against validation; preregister the mask size and cutoff. `repeatability_band` will not protect against a mask tuned on validation feedback.
- Confirm your excluded "outliers" are not the isolated labels or the trajectory extremes.

## Applies to (per dataset)
- **All three** — `var['train_mean']` and `var['train_variance']` ship train-only, so a variance/kurtosis audit is a `var`-column computation, not a pass over the matrix. Note the mask is applied to the **full** gene axis, so a curated mask may include genes outside the canonical HVG panel; the runner reports `feature_overlap_with_canonical_hvg` so a panel swap is visible in the record. `--layer` is a declared, frozen choice; `counts` is refused (`allow_count_models: false`), so in practice the representation is `X` and the only live decision is the mask.
- **pancreas** — highest leverage and highest risk. `X` reaches 13.0 and the top-variance genes (`GCG`, `INS`, `TTR`, `IAPP`, `REG1A`) are hormone transcripts 10-100x more abundant than anything else; they are simultaneously the true identity signal for the four largest labels *and* the genes most affected by the RPKM/count mixture in four batches.
- **lung** — `SFTPC`, `SFTPA1/2`, `SCGB1A1` dominate; they are real epithelial identity. The depth gap between protocols means an apparent "extreme cell" is usually a deep 10x cell, not a bad cell.
- **immune** — `HBB`, `HBA1/2`, `LYZ`, `S100A8/9` dominate; again real identity (erythroid, myeloid).

## Procedure
1. On train, compute per-gene variance and kurtosis, maximum absolute standardized values, and component loadings from the shipped `var['train_mean']`/`var['train_variance']` where possible.
2. Run a batch-stratified sensitivity check: would the leading components change under z-scaling or clipping, and are the same few genes controlling the loadings?
3. Preregister the mask size and cutoff (or derive them from a distributional knee / robust statistic) — do not sweep masks against validation.
4. Set `var['curation_selected']` to exclude only demonstrably unstable features; do not rescale or clip `X`.
5. Run with `--features curated`; record `feature_overlap_with_canonical_hvg` and confirm improvements persist across deterministic subsamples.

## Validation checks
- **Keep if** improvements persist across deterministic subsamples and do not reflect feature collapse.
- **Revert if** the mask is a hidden method-hyperparameter search or removes broad biological programs.

## Failure modes
- Scaling increases batch mixing while reducing biological conservation; tuning a mask against the same validation feedback overfits the benchmark.

## Evidence / sources
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (scaling improves batch removal at the cost of biological conservation; preprocessing ablations).
- Ahlmann-Eltze & Huber, *Nat Methods* 20:665-672, 2023, https://doi.org/10.1038/s41592-023-01814-1 (22-pipeline transformation benchmark; `log1p` + PCA is a strong default and the choice should be validated per downstream task).
