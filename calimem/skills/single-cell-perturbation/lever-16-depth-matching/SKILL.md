# Lever 16 — Sequencing-depth matching / equal subsampling
## One-line decision
Use this lever when perturbed and control groups differ in per-cell depth (total UMIs) and/or cell count, so a depth- or sample-size artifact would be read as a perturbation effect — most critical when the target is a *delta or distance* (LFC, E-distance). Treat lightly / avoid when subsampling would discard too much data; controlling depth as a covariate (size-factor normalization, total-counts as a feature) can be preferable to hard subsampling. Cross-ref lever 10 for cell-*number* standardization.

## Lever metadata
- **Group**: D — Cell-level cleaning & denoising
- **Strength**: Established
- **Acts on**: `obs.UMI_count` / `coverage`, depth derived from `layers['counts']`, per-perturbation cell counts; batch fields (`gemgroup`, `Batch_info`) to respect when subsampling
- **Evidence quality**: general-single-cell / DE/QC-best-practice (E-distance's cell-number dependence is explicitly documented in scPerturb; depth normalization is foundational practice; not provably optimal for every prediction model)

## What the agent does
Before computing per-perturbation effects (or building pseudobulk training targets), matches **sequencing depth** (total UMIs per cell) **and cell numbers** between each perturbed group and its control group — because both depth and cell-count imbalance bias the measured effect size, and either can be misread as a perturbation effect. scPerturb does this as **two separate operations** (there is no single `equal_subsampling` step): (i) **cell-count standardization** across perturbations before E-distance — drop perturbations with <50 cells, then subsample all to the smallest remaining (this is **lever 10**); and (ii) **UMI down-sampling** (`scanpy.pp.downsample_counts`) to a common per-cell depth, in its depth-sensitivity analysis. This lever centers on per-cell **depth** matching — typically subsample/downsample counts to a common depth — while respecting batch; for cell-*number* standardization see **lever 10**.

## The biology, explained
A **UMI (Unique Molecular Identifier)** is a random barcode tagged onto each captured RNA molecule before amplification, so duplicate PCR copies collapse to one count; **total UMIs per cell ≈ sequencing depth** = how many distinct molecules were actually detected. Deeper cells show more genes and higher counts for purely technical reasons. The **depth/library-size confound:** if perturbed and control groups differ in average depth (one condition sequenced shallower, or with less total RNA), apparent expression differences partly reflect *detection*, not *biology* — a classic confounder. The **cell-number bias of effect-size estimators:** distribution-distance measures are biased by sample size — for **E-distance** (the energy-statistic distance between perturbed and control single-cell distributions in scPerturb), the estimate *increases as the number of cells per perturbation decreases*, so unequal group sizes produce non-comparable effect magnitudes unless cells are standardized to equal counts; the E-test similarly loses power at low cell counts.

## Why it improves the training data / prediction
Equalizing depth and cell number removes a technical axis of variation that would otherwise leak into the supervision: it prevents the model from attributing depth- or sample-size-driven differences to the perturbation, and makes per-perturbation effect sizes/targets comparable across conditions and batches. This matters most when the prediction target is a *delta or distance* (log fold-change, E-distance) whose magnitude is sensitive to depth and N. **Evidence strength (faithful):** the cell-number dependence of E-distance is **explicitly documented in scPerturb** (motivating their equal-subsampling step), and depth normalization is foundational, established scRNA-seq practice. The honest note: subsampling **discards data**, trading variance reduction for fewer cells / lower counts; for a prediction pipeline it can be preferable to **control depth as a covariate** (size-factor normalization, including total-counts as a feature) rather than hard subsampling. Equal subsampling is the safe, benchmark-aligned default — not provably the optimum for every prediction model.

## Use when
- Perturbed and control groups differ in average per-cell depth (UMI_count), risking a detection-driven false effect.
- The prediction/effect target is a distance or delta (E-distance, LFC) whose magnitude is depth- and N-sensitive.
- Group cell counts are unequal and an E-distance/E-test will be computed (bias grows as cells-per-perturbation shrinks).
- A benchmark-aligned, defensible default is wanted to neutralize depth as a confounder.

## Do not use when / cautions
- Subsampling would discard a large fraction of cells/counts — consider covariate control (size factors, total-counts feature) instead.
- Groups are already depth- and count-matched — don't throw away data for no gain.
- Forgetting batch: subsample *within* `gemgroup`/`Batch_info` so matching doesn't scramble batch structure.
- For cell-*number* standardization specifically, defer to **lever 10** (drop <50-cell perturbations, then subsample to the smallest) — this lever is the **depth** half.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: `obs.UMI_count` and `coverage` for depth; also `gemgroup` to respect the 10x GEM/emulsion batch when subsampling.
- **Frangieh21 (Cas9 KO · covariate_transfer · MOI)**: `obs.UMI_count` for depth; match perturbed vs control per immune condition.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: derive depth from `layers['counts']` (no explicit UMI field); subsample perturbed vs control per cell line.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: derive depth from `layers['counts']`; respect `Batch_info` when matching.

## Procedure
1. On the **TRAIN split only**, compute per-cell depth (`obs.UMI_count`/`coverage`, or sum `layers['counts']`).
2. For each perturbed group and its matched control, compare depth distributions and cell counts.
3. **Depth**: downsample counts to a common per-cell depth (`scanpy.pp.downsample_counts`) where distributions differ materially — within batch.
4. **Cell number**: defer to lever 10 (drop <50-cell perturbations, subsample all to the smallest remaining), respecting batch.
5. Recompute effect sizes/targets on the matched data.
6. Consider the covariate-control alternative (size-factor normalization, total-counts as a feature); A/B against hard subsampling and keep whichever improves the validation metric.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- After matching, perturbed and control depth distributions and cell counts should overlap — residual imbalance means a confounder remains.
- Control-vs-control E-distance/LFC across matched groups should be ≈ 0 (no depth/N artifact leaking in).
- Confirm enough cells survive subsampling that per-perturbation effect estimates remain stable.

## Failure modes
- Over-subsampling — discards so many cells/counts that variance balloons, defeating the purpose.
- Matching depth but ignoring cell number (or vice-versa) — the unmatched axis still biases E-distance/LFC.
- Subsampling across batches — destroys batch structure and re-introduces confounding.
- Treating equal subsampling as provably optimal — it is the benchmark-aligned default; covariate control may serve a prediction model better.

## Evidence / sources
- Peidli S, Green TD, Shen C, et al., "scPerturb: harmonized single-cell perturbation data," *Nature Methods* 21:531–540, 2024 (introduces E-distance/E-statistics and the equal-subsampling harmonization; documents E-distance's dependence on cells-per-perturbation). https://doi.org/10.1038/s41592-023-02144-y · code: https://github.com/sanderlab/scPerturb
