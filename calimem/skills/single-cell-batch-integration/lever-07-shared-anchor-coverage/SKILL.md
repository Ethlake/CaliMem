# Lever 7 — Shared-anchor coverage across batches  (Core)

## One-line decision
Use this lever when correction is unstable across runs, or batches have few shared biological populations — preferentially retain cells that form reproducible cross-batch anchors while keeping broad within-type state coverage, and never manufacture anchors by relabeling cells.

## Lever metadata
- **Group**: B — Batch and sample composition
- **Strength**: Core
- **Acts on**: train-only `(batch, cell_type)` support, cross-batch nearest-neighbor reciprocity, anchor distances, and whether anchors span abundant *and* rare states; after every run read `model_metadata`: `reference_mutual_pair_counts`, `query_mutual_pair_counts`, `query_batches_without_anchors`, `query_cells_without_reference_batch`, and Harmony's `median_cluster_batch_purity_per_iteration`. Removes training cells only (row-drop) — no relabeling
- **Evidence quality**: assumption-explicit, policy-unbenchmarked (the shared-population assumption is explicit in Harmony's construction and in the MMD objective; "retain cells that form cross-batch correspondences" as a curation policy is a reasonable operationalization, not a benchmarked method)

## What the agent does
Audits, on train only, whether batches actually share biological populations — at label level *and* at expression level (cross-batch nearest-neighbour reciprocity) — and preferentially retains cells that form reproducible cross-batch correspondences, while keeping broad within-type state coverage around them. Never manufacture correspondences (anchors) by relabeling.

## The biology, explained
Every corrector in this package assumes, in its own way, that batches share biological populations. Harmony's diversity penalty pushes each soft cluster to draw from every batch — which is only sensible if every batch has cells that belong there; where it does not, the penalty drags unrelated biology together. ComBat estimates a per-batch location and scale that is meant to be a *technical* offset, and it is only technical if the batches are compositionally comparable — a batch that contains only endocrine cells has a genuinely different mean, and ComBat will remove that biology as if it were noise. The MMD penalty in `mmd` is the most explicit case: it directly minimises the distance between per-batch latent distributions, so if two batches genuinely contain different cell types, matching their distributions *is* the overcorrection.

## Why it improves the training data / prediction
Shared populations are needed **twice**: once so the reference's own batches can be brought together during `fit`, and again at `transform` so each query cell lands somewhere the reference actually covers. Reference curation that thins out a population a query batch would have matched degrades the query mapping directly — a failure mode that did not exist under the old transductive contract, where the evaluation cells were in the fit anyway. Check `query_cells_without_reference_batch` in the runner's `model_metadata` before and after any composition change, and check `graph_connectivity` per cell type: a type that shatters into per-batch islands is the measurable signature of a population that stopped being shared. **Evidence strength:** the shared-population assumption is explicit in Harmony's construction and in the MMD objective; "retain cells that form cross-batch correspondences" as a *curation policy* is a reasonable operationalization, not a benchmarked method.

## Use when
- Correction is unstable across runs.
- Batches have few shared biological populations.

## Do not use when / cautions
- Every corrector here assumes shared populations exist — Harmony's diversity penalty pushes each cluster to draw from every batch, and `mmd` directly minimises the distance between per-batch latent distributions. Where the assumption fails, matching the batches *is* the overcorrection.
- **New under the inductive contract:** anchors are needed twice — to merge the reference's own batches, and to attach each *query* batch to the corrected reference. Thinning the populations a query batch would have matched degrades the query mapping directly and triggers the batch-mean-offset fallback.
- Revert if anchor selection contracts continuous states or removes legitimate batch-unique populations.

## Applies to (per dataset)
- **pancreas** — the textbook case. `smarter` (1,492 cells) contains **only alpha, beta, delta and gamma cells**, so it can only correspond through the four endocrine types and has *no* possible correspondence with acinar, ductal, stellate, endothelial, schwann or immune cells. Fourteen of the 126 (batch x cell type) training cells are structurally zero. Removing endocrine cells from `smarter` or from its counterpart batches breaks the only bridge that batch has.
- **lung** — 89 of the 272 (batch x cell type) training cells are empty. `Type 1` exists only in `B1`-`B4`, so those four batches correspond to the twelve 10x batches through the *other* shared types. Measured spread: `B cell` and `Fibroblast` are in all 16 batches, `Macrophage` in 15, and `Ciliated`, `Endothelium` and `Secretory` in 14 each — those six are the whole bridge. (`T/NK cell` is in 13 and `Type 1` in only 4.)
- **immune** — 53 of 160 cells empty; the smallest non-empty (batch, cell type) training cell has 4 cells. `CD14+ Monocytes` and `CD16+ Monocytes` are the only types present in all ten batches, so they are the backbone every balancing rule will lean on — protect their within-type diversity rather than reducing them to centroids.

## Procedure
1. On the **TRAIN split only**, audit `(batch, cell_type)` support and cross-batch nearest-neighbour reciprocity; measure anchor distances and whether anchors span abundant *and* rare states.
2. Preferentially retain cells that form reproducible cross-batch correspondences while maintaining broad within-type state coverage around them.
3. Never manufacture anchors by relabeling cells (batch and cell-type values are immutable).
4. After every run read `model_metadata`: `reference_mutual_pair_counts`, `query_mutual_pair_counts`, `query_batches_without_anchors`, `query_cells_without_reference_batch`, and Harmony's `median_cluster_batch_purity_per_iteration`.
5. Confirm `query_cells_without_reference_batch` stayed at 0 and `graph_connectivity` per cell type did not fall; keep only if cross-batch connectivity rises and the gain exceeds `repeatability_band`.

## Validation checks
- **Keep if:** cross-batch connectivity rises while type separation and isolated-label scores remain healthy.
- **Revert if:** anchor selection contracts continuous states or removes legitimate batch-unique populations.
- Check `query_cells_without_reference_batch` and per-cell-type `graph_connectivity` before and after any composition change.

## Failure modes
- Every corrector here assumes shared populations exist — Harmony's diversity penalty pushes each cluster to draw from every batch, and `mmd` directly minimises the distance between per-batch latent distributions. Where the assumption fails, matching the batches *is* the overcorrection. **New under the inductive contract:** anchors are needed twice — to merge the reference's own batches, and to attach each *query* batch to the corrected reference. Thinning the populations a query batch would have matched degrades the query mapping directly and triggers the batch-mean-offset fallback.

## Evidence / sources
- Haghverdi, Lun, Morgan & Marioni, *Nat Biotechnol* 36:421-427, 2018, https://doi.org/10.1038/nbt.4091 (MNN; the shared-population assumption and the mutual-neighbour construction).
- Korsunsky et al., *Nat Methods* 16:1289-1296, 2019, https://doi.org/10.1038/s41592-019-0619-0 (Harmony; diversity penalty and cluster-weighted correction).
- Welch et al., *Cell* 177:1873-1887, 2019, https://doi.org/10.1016/j.cell.2019.05.006 (LIGER/iNMF; shared vs dataset-specific metagenes).
- Tran et al., *Genome Biology* 21:12, 2020, https://doi.org/10.1186/s13059-019-1850-9 (14-method benchmark; the "non-identical cell types across batches" scenario is where methods diverge most).
