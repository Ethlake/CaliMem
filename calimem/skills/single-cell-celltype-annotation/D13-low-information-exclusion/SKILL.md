# Lever D13 — Low-information cell exclusion
## One-line decision
Use this lever when a source group shows a distinct low-complexity tail, or one label's cells cluster at the bottom of the depth distribution — remove only strong joint outliers on `log1p(ncounts)`/`log1p(ngenes)` computed **within each source group**, subject to the §B8 floors. A global cutoff on these fields is a technology filter wearing a QC costume, and on these files there is no empty-row debris to remove.

## Lever metadata
- **Group**: D — Cell-level cleaning
- **Strength**: Established
- **Acts on**: `obs['ncounts']`, `obs['ngenes']` (both derived from the authoritative layer at build time), and the source and label axes to stratify within — realized as **removal of training rows** (drop cells), never as a value edit. Train rows only.
- **Evidence quality**: Established as general QC, not demonstrated for annotation accuracy — the MAD-based, jointly-judged, source-stratified formulation is the sc-best-practices recommendation and Ilicic et al. show a multi-feature classifier beats single-threshold rules, but none of it establishes a macro-F1 gain on a reference-based annotation task.

## What the agent does
Drops training cells whose library size (`obs['ncounts']`) or complexity (`obs['ngenes']`) marks them as failed captures, using a **robust, source-stratified, two-sided** rule — e.g. flag beyond *k*·MAD on `log1p(ncounts)` and `log1p(ngenes)` computed **within each `obs['batch']`/`obs['protocol']`** — and judging the covariates jointly rather than one at a time. Also removes any cell with an empty or near-empty source row. Retention floors from §B8 apply. **This is a row drop, not a value edit**: compute median and MAD of `log1p(ncounts)` and `log1p(ngenes)` within each source group, remove only strong joint outliers (5 MADs is the best-practices default), and never threshold one covariate in isolation.

## The biology, explained
A cell with very few detected molecules and very few detected genes usually reflects a failed capture, a droplet containing only ambient RNA and no intact cell, or a cell that ruptured and leaked its cytoplasm before lysis. Its measured vector is mostly background, so it belongs to no class. The complication is that **low complexity is also a real biological property**: erythrocytes, platelets/megakaryocytes, and plasma cells are genuinely dominated by a handful of transcripts and legitimately detect few genes. And low complexity is a *protocol* property too — inDrops cells in `pbmc_crossprotocol` have a median of 184 detected genes, which would be flagged as dead on any threshold calibrated on 10x v3 (median 810).

## Why it improves the training data / prediction
An ambient-only "cell" carries the sample-average profile under a specific class label — it is a mislabelled cell in the §A2 sense and it pulls that class's region toward the global mean, which is materially damaging for a linear boundary and for `ssvae`'s class-indexed latent prior. Removing them tightens each class's region. **Evidence strength: established as general QC, not demonstrated for annotation accuracy.** Filtering on counts and genes detected is universal practice and the MAD-based, jointly-judged, source-stratified formulation is the sc-best-practices recommendation; Ilicic et al. showed that a multi-feature classifier detects low-quality cells substantially better than single-threshold rules. Neither establishes a macro-F1 gain on a reference-based annotation task. The specific hazard is quantified above: because depth varies 13× across protocols within a single file, a *global* threshold is a protocol filter wearing a QC costume, and because rare classes are also the low-RNA classes, a global threshold is a rare-class filter too. Stratify by source, be permissive, and log per class.

## Use when
- A source group shows a distinct low-complexity tail.
- One label's cells cluster at the bottom of the depth distribution.

## Do not use when / cautions
- **Revert if** the rule removes a disproportionate share of a naturally low-RNA class (megakaryocytes/platelets, plasma cells) or of one source.
- **A global cutoff on these fields is a technology filter wearing a QC costume.** Verified medians on `pancreas_crosstech`: `ngenes` 1,702–2,076 across the four training inDrop runs versus 7,053 on `fluidigmc1` and 6,073 on `smartseq2` in evaluation; `ncounts` medians span ~4.6e3 (inDrop) to ~1.3e6 (Fluidigm C1). On `pbmc_crossprotocol` the gap is 2× *within training alone* (v2 median 505 genes, v3 810) and 4× to validation (`inDrops` 184). A threshold learned on the training chemistry is meaningless for the evaluation chemistries — and you cannot see those, by protocol.
- There is **no empty or near-empty row to remove** on any shipped file: the minimum per-cell `ngenes` is 755 (`pancreas_crosstech`), 275 (`pbmc_open_set`) and 55 (`pbmc_crossprotocol`), and on all three the minimum is attained by a *training* cell, so what a MAD rule reaches for is the ordinary lower tail of a healthy distribution, not debris.
- A filter that removes much on `pbmc_open_set` (single protocol, narrow depth distribution) is mis-specified.


## Applies to (per dataset)
- **`pancreas_crosstech`** — stratify on `obs['batch']` (`inDrop1`–`inDrop4`, medians 4,647–5,958 counts). Note `ncounts` here sums *fractional* source values, so it is not a molecule count and a UMI-calibrated threshold is meaningless; use the within-batch distribution, never an absolute number.
- **`pbmc_crossprotocol`** — the strongest case for stratification: training medians are 1,878 counts / 505 genes (v2) and 3,813 / 810 (v3), a 2× gap *within the training set alone*. Also the dataset with the lowest absolute floor: the shallowest **training** cell has `ncounts` 79 and the least complex has `ngenes` 55 (v3 both times), which is below the *median* inDrops validation cell — proof on its own that an absolute count/gene threshold here is a protocol filter, not a quality filter.
- **`pbmc_open_set`** — a single protocol and a narrow depth distribution (train median ≈1,280 counts / ≈520 genes, minimum 527 counts / 275 genes), so there is little to remove; a filter that removes much here is mis-specified. The floor is high in absolute terms — no training cell falls below 527 counts or 275 genes — which is what "there is no failed-capture tail here" looks like when you check it instead of assuming it.

## Procedure
1. On the **TRAIN split only**, compute the median and MAD of `log1p(ncounts)` and `log1p(ngenes)` **within each `obs['batch']`/`obs['protocol']`** source group.
2. Flag cells beyond *k*·MAD (5 MADs is the best-practices default) on the covariates **jointly** — never threshold one in isolation — plus any empty or near-empty source row.
3. Apply the removal subject to the §B8 per-label and per-`(class, source)` floors; report any stratum that was ineligible rather than forcing the filter through.
4. Log removals per class and per source; confirm losses are not concentrated in one class or one source.
5. Validate before writing (S3); A/B against the parent and keep only if the development metric holds or improves.

## Validation checks
- **Keep if** macro F1 improves or holds while a technical outlier axis shrinks, and losses are not concentrated in one class or source.
- **Revert if** the rule removes a disproportionate share of a naturally low-RNA class (megakaryocytes/platelets, plasma cells) or of one source.

## Failure modes
- **A global cutoff on these fields is a technology filter wearing a QC costume.** `ngenes` medians run 1,702–2,076 (training inDrop) versus 7,053 (`fluidigmc1`) / 6,073 (`smartseq2`) in evaluation on `pancreas_crosstech`; the `pbmc_crossprotocol` gap is 2× within training and 4× to validation. A threshold learned on the training chemistry is meaningless for the (unseen) evaluation chemistries.
- There is **no empty or near-empty row to remove**: minimum per-cell `ngenes` is 755 / 275 / 55 across the three files, each attained by a *training* cell, so a MAD rule reaches the ordinary lower tail of a healthy distribution, not debris.
- A filter that removes much on `pbmc_open_set` (single protocol, narrow depth distribution) is mis-specified.

## Evidence / sources
- Heumos L, et al. 2023, **Nature Reviews Genetics** 24:550–572. https://doi.org/10.1038/s41576-023-00586-w (QC chapter: MAD-based thresholds, joint covariate judgement, per-batch application; https://www.sc-best-practices.org/preprocessing_visualization/quality_control.html).
- Ilicic T, Kim JK, Kolodziejczyk AA, et al. 2016, *Classification of low quality cells from single-cell RNA-seq data*, **Genome Biology** 17:29. https://doi.org/10.1186/s13059-016-0888-1 (multi-feature low-quality-cell detection outperforming single thresholds).
- Luecken MD & Theis FJ 2019, **Molecular Systems Biology** 15:e8746. https://doi.org/10.15252/msb.20188746
