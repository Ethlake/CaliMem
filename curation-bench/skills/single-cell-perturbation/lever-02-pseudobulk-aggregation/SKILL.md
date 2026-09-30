# Lever 2 — Pseudobulk aggregation & granularity
## One-line decision
Use this lever when rare perturbations give high-variance labels, or you want to drop thinly-covered groups before they teach the model noise. Treat lightly / avoid when every group is already deeply covered, or when coarsening granularity would average away genuinely cell-line/condition-specific responses.

## Lever metadata
- **Group**: A — Target construction
- **Strength**: Core
- **Acts on**: cells-per-`(perturbation × covariate)` counts derived from `obs` identity fields (`cell_line`, perturbation/guide, condition, batch); the count matrix the harness means-aggregates
- **Evidence quality**: demonstrated-for-perturbation-prediction (one of the strongest-evidenced levers; pseudobulk superiority for DE is demonstrated, and pseudobulk is the near-universal prediction target/metric in the corpus)

## What the agent does
Decides which cells/groups feed the per-perturbation mean (the pseudobulk profile used as target/eval unit). Curation decisions: (a) **grouping granularity** — aggregate per `(donor/line × cell-type × perturbation × condition)`, or pool more coarsely to `(perturbation)` only; (b) **minimum cells per group** — a floor below which a pseudobulk is too noisy: enforce ~200–500 cells for a perturbation to be statistically *distinguishable*, and drop perturbations with **<50 cells** outright; (c) **mean vs sum**; (d) **single-cell view vs aggregate view**. For the cosine-LFC targets in this project the pseudobulk **mean** is the standard prediction unit. The frozen harness performs the mean aggregation; the agent controls *which cells and which groups* are allowed to feed it.

## The biology, explained
A single cell's transcriptome is extremely sparse: most genes read 0 not because they are off but because the molecule wasn't captured (**dropout**), and total counts vary widely. Two cells in identical biological states can look very different. **Pseudobulk** — averaging/summing counts across cells sharing a `(replicate, condition)` label — recovers a stable, bulk-RNA-seq-like profile and, crucially, treats the **biological replicate** (donor/batch/line), not the cell, as the unit of replication. The statistical issue it fixes is **pseudoreplication**: thousands of cells from one donor are *not* thousands of independent samples; they are repeated measurements of one donor, so per-cell tests massively over-count evidence and inflate false positives (Squair 2021; Crowell 2020 muscat). For a *label*, the per-perturbation mean is exactly a pseudobulk, and its reliability scales with the number of cells behind it. (Corpus tally: 94 papers read; 86 do perturbation prediction; 55/86 ≈ 64% use pseudobulk in training-target and/or evaluation.)

## Why it improves the training data / prediction
Three mechanisms: (1) **variance reduction** — averaging N cells shrinks per-gene sampling noise ~1/√N, making the LFC label dramatically more stable (why ~two-thirds of the corpus uses pseudobulk for target/metric); (2) **correct unit of replication** — aggregating to donor/batch removes pseudoreplication-driven false signal that would otherwise teach spurious gene responses; (3) **granularity controls confounding** — aggregating *within* `(line × condition × pert)` keeps cell-type- and condition-specific responses separate (essential when the same perturbation acts differently across the 3–6 lines / immune or cytokine conditions), whereas pooling across them averages away real biology. The minimum-cells floor guards against high-variance pseudobulks from rare perturbations. **Evidence strength (faithful):** among the *strongest-evidenced* levers here. Pseudobulk's superiority for single-cell DE is demonstrated against gold-standard matched bulk/single-cell data (Squair 2021), formalized in simulation+method (Crowell 2020, muscat), and re-confirmed with a balanced metric (MCC) after a methodological dispute (Murphy & Skene 2022). The benefit is *most rigorously established for DE/false-discovery control*; its use as the *prediction target* is near-universal in the corpus and is the metric most benchmarks score on, so improvement-of-the-target is well supported even where end-to-end predictor-accuracy ablations are dataset-specific.

## Use when
- Some perturbations are rare and their per-group LFC swings wildly run-to-run.
- You want to drop thinly-covered groups (< floor) rather than train on noise.
- The same perturbation has divergent effects across lines/conditions and you must keep them distinct.
- You need a stable, bulk-like target for the cosine-LFC objective.

## Do not use when / cautions
- Pooling across `(line × condition)` when responses genuinely differ there — you erase real, learnable biology.
- Setting the floor so high that the combo perturbations (the prediction object in Norman19) get dropped.
- Treating per-cell counts as independent replicates (pseudoreplication) when reasoning about reliability.
- Coarsening to `(perturbation)` only when downstream eval is per-`(perturbation × covariate)`.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: group by `guide_identity` (single vs 2-gene combo) within/over `gemgroup`; combos are the prediction object, so granularity must keep each combo distinct.
- **Frangieh21 (Cas9 KO · covariate_transfer)**: group by `(KO × immune condition)`; `UMI_count` informs which cells/groups have enough depth.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: group by `(GBM line × gRNA_id/guide_number × drug × dose)` — a high-granularity grid (3 lines × 529 KO × 5 drugs × 3 doses), so cells-per-group can be thin; the floor and whether to pool over dose are live decisions.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: group by `(line × guide × cytokine)`, respecting `Batch_info`; `mixscale_score` can keep only knocked-down cells before aggregating, raising target fidelity.

## Procedure
1. On the **TRAIN split only**, count cells per intended group `(line × pert × condition[, batch])`.
2. Drop groups with **<50 cells**; flag groups under ~200–500 as low-confidence (distinguishability threshold).
3. Choose granularity to match how the eval splits perturbations (do not pool away covariates the eval keeps distinct).
4. Optionally pre-filter cells (e.g. escaping cells via a knock-down score) before they enter the group.
5. Let the frozen harness compute the per-group mean; the agent only governs membership.
6. Sweep the floor and granularity; keep settings that improve the validation metric without dropping required objects (e.g. combos).

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit paired with rank ≈ 0.5 = mode collapse).
- Per-group cell-count histogram: confirm no retained group sits below the floor; check how many perturbations were dropped.
- Stability check: re-aggregate on a random half of each group's cells; large LFC drift signals the group is still under-powered.

## Failure modes
- Floor too low → high-variance pseudobulks leak noise into the target; floor too high → loses rare-but-real perturbations (combos).
- Over-coarse granularity averages line/condition-specific effects into a meaningless mean.
- Assuming end-to-end predictor-accuracy gains are as ironclad as the DE-level evidence — the strongest evidence is for the target/DE, not every downstream ablation.

## Evidence / sources
- Squair, Gautier, et al. 2021, *Nature Communications* 12:5692, "Confronting false discoveries in single-cell differential expression." https://doi.org/10.1038/s41467-021-25960-2
- Crowell, Soneson, Germain, et al. 2020, *Nature Communications* 11:6077, "muscat detects subpopulation-specific state transitions … (pseudobulk DS analysis)." https://doi.org/10.1038/s41467-020-19894-4
- Murphy & Skene 2022, *Nature Communications* 13:7851, "A balanced measure shows superior performance of pseudobulk methods in single-cell RNA-sequencing analysis" (MCC re-benchmark). https://doi.org/10.1038/s41467-022-35519-4
