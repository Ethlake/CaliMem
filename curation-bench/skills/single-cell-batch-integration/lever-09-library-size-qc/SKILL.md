# Lever 9 — Within-batch robust library-size and detected-gene QC  (Established)

## One-line decision
Use when low-complexity or extreme-depth cells form batch-specific tails. Remove only strong outliers with a preregistered robust rule (e.g. five MADs) computed **within each batch**, judging depth and detected genes jointly — never a global cutoff, which is secretly a technology filter. QC here **removes cells only**; it never decontaminates, imputes, or rewrites values in place.

## Lever metadata
- **Group**: C — Cell and sample quality
- **Strength**: Established
- **Acts on**: per-cell depth and complexity columns read on **train only** — log library size and detected genes within each batch (lung `nUMI`/`nGene`; immune `n_counts`/`n_genes`, with `n_counts` NaN on all `Villani` cells; pancreas ships none), preferably also within broad cell-type strata; median/MAD and bivariate outlier diagnostics. The only permitted output is a training-cell drop plus the frozen `var['curation_selected']` gene mask — no `X`/`counts` value is altered.
- **Evidence quality**: established general scRNA-seq QC methodology (MAD-based, covariate-joint, batch-aware thresholds; Luecken & Theis 2019, Heumos et al. 2023), but **no published evidence that library-size QC improves an integration score** — validate empirically against the full scIB metric panel.

## What the agent does
Works in log space, computes robust centres and scales (median and MAD — `MAD = median(|x_i - median(x)|)`, an outlier-insensitive spread estimate) **within each batch**, optionally within broad and sufficiently-supported cell-type strata, and removes only strong joint outliers using a preregistered robust rule (e.g. five MADs), with a per-batch and per-type support floor. Inspects both tails: very low values indicate empty or damaged cells; very high values can indicate doublets or genuinely large cells. Judges the covariates jointly, never one in isolation. The only permitted action is a training-cell row drop — scores motivate the drop, but no value is ever decontaminated, imputed, or rewritten in place.

## The biology, explained
Library size and detected genes depend on the protocol first and the cell type second. A plate-based full-length protocol produces one to two orders of magnitude more counts per cell than a droplet protocol; within a protocol, a small resting lymphocyte genuinely has less RNA than a large macrophage. A **global** minimum or maximum therefore acts as an undocumented batch and cell-type filter, and it will preferentially delete exactly the shallow protocols and the low-RNA cell types that are hardest to integrate — which *raises* apparent mixing by removing the hard cases.

## Why it improves the training data / prediction
Removing genuinely empty or ruptured cells removes rows whose profile is mostly ambient background, which otherwise appears as a batch-shared low-complexity cloud that anchors and clusters spuriously. **Evidence strength:** general scRNA-seq QC methodology (Luecken & Theis 2019; Heumos et al. 2023 recommend MAD-based, covariate-joint, batch-aware thresholds rather than fixed cutoffs). There is **no published evidence that library-size QC improves an integration score**, and in this package the risk is measurable and large — see below. Report the retained fraction by batch and type; a gain obtained by deleting a hard batch is not curation, and every canonical batch must remain.

## Use when
- Low-complexity or extreme-depth cells form batch-specific tails.
- A per-cell depth/detected-gene covariate exists and can be assessed *within* each batch (and, where support allows, within broad cell-type strata).
- You can judge library size and detected genes **jointly** rather than filtering on one in isolation.

## Do not use when / cautions
- **Revert if** thresholds prune naturally low-RNA cell types or favor high-depth technologies.
- **Failure mode:** a global cutoff is effectively a technology filter; aggressive QC improves apparent mixing by deleting the hard populations.
- Treat missing depth (immune `n_counts` NaN on `Villani`) as **unknown, never zero** — imputing zero would make the whole Smart-seq2 batch look empty.
- QC removes cells only. Never decontaminate/impute/rewrite values in place; use scores strictly as diagnostics that motivate a row drop.

## Applies to (per dataset)
- **pancreas** — **there is no per-cell QC column at all.** No `n_counts`, no `n_genes`, no mito. `obs['size_factors']` is a scran pooled size factor, not a library size. You could sum `layers['counts']`, but its median row sum ranges from 4,645 (`inDrop3`) to 1,274,876 (`fluidigmc1`) — a 274x spread driven entirely by representation, so a cross-batch threshold is meaningless and even a within-batch one is being computed on RPKM in four batches. In practice: treat this lever as unavailable on pancreas unless you can justify a strictly within-batch rank-based rule and say so.
- **lung** — fully actionable via `obs['nUMI']` and `obs['nGene']`, and the most instructive cautionary example in the package. Median `nUMI` is 4,716-13,586 in the twelve 10x batches and **551-645** in the four drop-seq batches. Measured on training cells: `nUMI < 1000` removes **4,881 cells, 100% of them drop-seq**, including **233 of the 296 `Type 1` cells** — an isolated label. Even `nUMI < 500` removes 2,867 cells, again all drop-seq, and 128 of 296 `Type 1`. A within-batch MAD rule removes a few dozen cells per batch and does not do this.
- **immune** — `obs['n_counts']` and `obs['n_genes']` are real, but `n_counts` is **NaN for all 1,022 `Villani` cells** (714 in train) because that batch is TPM. `n_genes` is complete for all cells and is the only depth-like covariate defined everywhere. Treat NaN as unknown — never impute it as zero, which would make the whole Smart-seq2 batch look empty.

## Procedure
1. On the **train split only**, choose the depth/complexity covariate that actually exists for the dataset (lung `nUMI`/`nGene`; immune `n_counts`/`n_genes`; pancreas: none — skip or justify a strictly within-batch rank rule).
2. Compute median and MAD **within each batch**, optionally within broad, sufficiently-supported cell-type strata; assess library size and detected genes **jointly** (bivariate), never one in isolation.
3. Flag only strong joint outliers under a preregistered robust rule (e.g. five MADs), inspecting both tails.
4. Enforce a per-batch and per-type support floor before dropping; treat missing values (e.g. immune `n_counts` on `Villani`) as unknown, never zero.
5. Drop the flagged training cells; record the retained fraction by batch and by cell type and confirm every canonical batch survives.

## Validation checks
- **Keep if** technical outlier axes shrink without disproportionate batch/type losses.
- **Revert if** thresholds prune naturally low-RNA cell types or favor high-depth technologies.
- Report retained counts by batch and cell type; every canonical batch must remain and all support floors must hold with margin.
- Validate any effect through the complete scIB metric panel, not a single-axis mixing gain.

## Failure modes
- A global cutoff is effectively a technology filter; aggressive QC improves apparent mixing by deleting the hard populations.

## Evidence / sources
- Luecken & Theis, *Mol Syst Biol* 15:e8746, 2019, https://doi.org/10.15252/msb.20188746.
- Heumos et al., *Nat Rev Genet* 24:550-572, 2023, https://doi.org/10.1038/s41576-023-00586-w (QC chapter: MAD rules, joint covariates, batch-aware thresholds).
- Ilicic et al., *Genome Biology* 17:29, 2016, https://doi.org/10.1186/s13059-016-0888-1 (low-quality-cell classification; univariate cutoffs are poor discriminators).
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (the metric panel that any QC effect here must be validated against).
