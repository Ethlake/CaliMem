# Lever 10 — Minimum-support thresholds
## One-line decision
Use this lever when perturbations are backed by too few or too-shallow cells, so their pseudobulk deltas (and the E-statistics of lever 9) are dominated by sampling noise. Treat lightly / avoid when every perturbation already has ample, deep cells (rare in condition-diluted screens).

## Lever metadata
- **Group**: C — Perturbation & guide selection
- **Strength**: Established
- **Acts on**: per-perturbation cell counts, `layers['counts']` depth (UMIs/cell), `UMI_count`/`coverage` where provided
- **Evidence quality**: mixed/cautionary — the *existence* of a stabilization regime is demonstrated-for-perturbation (scPerturb); the *specific* numbers are order-of-magnitude design guidance, not universal constants

## What the agent does
Drop perturbations with **too few cells** or **too-shallow sequencing**. Practical floors (scPerturb design analysis): **~200–500 cells/perturbation** for an E-test-distinguishable effect, and **~1,000 UMIs/cell** average (significant-perturbation count saturates near ~500 UMIs/cell; ~1,000 is the recommended guideline — note the raw E-distance keeps rising with depth and does not plateau). scPerturb also **drops perturbations with <50 cells** before computing distances; for low-MOI screens (Frangieh21) the SCEPTRE floor is lower (~50–65 cells/perturbation). Complementary *pairwise* floor (SCEPTRE low-MOI QC): keep a target–response pair only if it has **≥7 treatment and ≥7 control cells with nonzero expression** of the response gene. Pairs with lever 2.

## The biology, explained
Each cell is a noisy, sparse draw: scRNA-seq captures only a fraction of a cell's transcripts (often a few thousand of ~10⁴–10⁵ molecules), so a low-UMI cell has high per-gene Poisson/dropout noise. A perturbation's pseudobulk averages over its cells, so its variance scales roughly like (per-cell noise)/(number of cells). The **E-distance is inflated at small cell counts** — even after bias-correction a residual inflation persists (PCA cannot represent the low-sample regime), so cell counts should be standardized/subsampled before E-distances are compared across perturbations. The **E-test itself stays calibrated** at low count (its permutation null accounts for the cell-count difference); what degrades is statistical *power*. "Support" has two axes: *cell count* (replicate cells per perturbation) and *depth* (UMIs/cell).

## Why it improves the training data / prediction
Low-support perturbations contribute high-variance labels: a pseudobulk delta from 30 shallow cells can point in nearly any direction, so the model either fits noise (overfitting) or is unfairly penalized at evaluation. Removing them tightens the label distribution and stops a few badly-estimated targets from dominating a cosine/MSE average. **Honest evidence strength:** the existence of a stabilization regime for E-statistics vs cell count and depth is *demonstrated* in scPerturb and motivates their recommendations; the *specific* numbers (~200–500 cells, ~1,000 UMIs) are order-of-magnitude guidance, not a universal constant — the right threshold depends on effect size and cell type and should ideally be set where the E-distance-vs-cell-count curve plateaus for *your* data. This is partly QC and partly prediction-relevant (it directly governs label reliability).

## Use when
- Cells are diluted across many conditions (drug×dose, cytokine, immune state), so per-condition counts fall low.
- Combos have fewer cells than singles (Norman19) and you need reliable combo deltas.
- You are about to compute lever-9 E-distances and want comparable, count-standardized inputs.

## Do not use when / cautions
- A blanket floor would be applied without checking the plateau for your data — calibrate the threshold, don't import the number blindly.
- Counts have not been standardized before cross-perturbation comparison — do that first, or the E-distance ranking reflects count, not biology.
- It would touch eval/test — TRAIN cells only; the floor selects what to retain in the training pool.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: `UMI_count` and `coverage` give per-cell depth and per-guide support directly; combos tend to have fewer cells than singles, so combo targets are the ones to watch.
- **Frangieh21 (Cas9 KO · covariate_transfer)**: `UMI_count` per cell; counts split across 3 immune conditions; use the lower low-MOI floor (~50–65 cells/pert).
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: cell counts per (`gRNA_id` × drug × dose) are diluted across 5 drugs × 3 doses — this lever bites hardest here; many condition cells fall below the floor even when the gene is well-covered overall.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: per (`guide` × cytokine) counts via `Batch_info`/`guide`; total UMIs/cell directly checkable.

## Procedure
1. On the **TRAIN split only**, compute per-perturbation cell counts at the analysis granularity (gene × condition where conditions are present).
2. Compute per-cell depth (UMIs/cell) from `layers['counts']` or read `UMI_count`/`coverage`.
3. Drop perturbations below the cell-count floor (start ~200–500; ~50–65 for low-MOI Frangieh21; hard <50 drop always).
4. Drop/flag cells below the depth guideline (~1,000 UMIs/cell) before pseudobulking.
5. For pairwise DE, enforce ≥7 nonzero treatment and ≥7 nonzero control cells per target–response pair.
6. Standardize/subsample remaining perturbations to a common cell count before computing E-distances.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- Plot E-distance (or label-variance) vs cell count for your data and confirm the threshold sits at/after the plateau.
- After applying the floor, confirm retained perturbations still cover the test neighbourhood (hand off to lever 12).

## Failure modes
- Importing the ~200–500 / ~1,000 numbers as hard constants when your effect sizes differ — over- or under-filtering.
- Filtering on cell count without standardizing — comparisons still confounded by count.
- Aggressive floors gut condition-diluted strata (McFaline23), shrinking coverage of the condition grid.

## Evidence / sources
- Peidli, Green, Shen, et al. (2024), *scPerturb*, Nature Methods 21:531-540 — minimum-cell-count / read-depth design recommendations and E-statistic stabilization. https://doi.org/10.1038/s41592-023-02144-y
- Székely & Rizzo (2013), J. Stat. Plan. Inf. 143(8):1249-1272 — small-sample bias of the energy distance. https://doi.org/10.1016/j.jspi.2013.03.018
- Barry, Roeder, Katsevich (2024), *SCEPTRE at low MOI*, Genome Biology 25:124 — low-MOI cell-count floor and pairwise ≥7/≥7 nonzero-cell QC. https://doi.org/10.1186/s13059-024-03254-2
