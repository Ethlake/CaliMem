# Lever 13 — Geometric sketch/core-set selection  (Established)

## One-line decision
Use this lever when the training set is redundant or dominated by dense populations — select a deterministic geometric sketch that covers transcriptomic space rather than reproducing its density, then enforce rare-state and support floors.

## Lever metadata
- **Group**: D — Geometry and biological coverage
- **Strength**: Established
- **Acts on**: density in a train-only PCA space of the masked matrix, sketch inclusion frequencies, batch/type representation, and stability over fixed seeds. Drops training rows only (downsamples dense regions); sets no genes.
- **Evidence quality**: geometric sketching is demonstrated to preserve rare structure at reduced cell counts for downstream analysis; its benefit as an *integration-reference* construction is untested.

## What the agent does
Selects a subset that **covers transcriptomic space** rather than reproducing its density — a geometric sketch — constructed in a train-only representation and preferably **within batch**, with rare-state and support floors enforced afterwards, a fixed seed, and ties broken by stable cell ID. A sketch is a selected subset, **never synthetic cells**. Record the original and retained density distributions. **Under the inductive contract, prefer coverage-based re-weighting at roughly constant size over compression — the reference is the model.** Note that the action space is a pure row-subset (drop training cells + one gene mask); it cannot literally *re-weight* cells, so "re-weighting by coverage" is realized here as **downsampling the densest regions/batches while retaining coverage of the sparse ones**, not by attaching weights.

## The biology, explained
Random sampling preserves frequencies, so a population that is 45% of the data stays 45% of the sample and a population that is 0.5% stays 0.5%. Geometric sketching instead covers the *support* of the distribution: it partitions the low-dimensional space into approximately equal-volume cells and samples from each, so rare states are retained with far fewer total cells. For integration this is attractive because dense batches contain enormously redundant cells — the `10X` batch here is a single library of 10,727 cells.

## Why it improves the training data / prediction
Two mechanisms now pull in opposite directions. In favour: a covering subset gives each biological region comparable influence on the estimated correction, which is exactly what a batch-dominated PCA basis lacks. Against: the reference *is* the model, so a sketch that is much smaller than the original strictly reduces the data every per-batch parameter is estimated from, and the per-model penalty is real (`combat` about -0.08 at 1% retention on pancreas/val). The defensible use is therefore **re-weighting by coverage at roughly constant size**, or a modest reduction of the densest batch only — not aggressive compression. Compare selection Jaccard and metric stability across prespecified subsamples; if minor perturbations select entirely different cells, the apparent benefit will not reproduce. **Evidence strength:** geometric sketching is demonstrated to preserve rare structure at reduced cell counts for downstream analysis; its benefit as an *integration-reference* construction is untested.

## Use when
- The training set is redundant or dominated by dense populations.

## Do not use when / cautions
- **Revert if** sketching selects technical extremes, breaks shared anchors, or changes materially across seeds.
- Global uniform sampling misses rare states; pure geometric sketches overselect QC outliers; and aggressive compression measurably costs the correctors (`combat` about -0.08 at 1% retention).
- The contract is a pure row-subset: you cannot attach cell weights. "Coverage re-weighting at constant size" must be implemented as downsampling dense groups, never as duplicating or up-weighting sparse ones.
- Build the sketch in a train-only PCA of the masked matrix; do not use the evaluation embedding, and do not use `cell_type` as the stratifier if you intend to claim the selection is label-free (see lever 16).

## Applies to (per dataset)
- **immune** — the best candidate: `10X` is 10,727 cells from one v3 library (7,511 in train), and its own largest populations are `CD14+ Monocytes` (3,388) and `CD4+ T cells` (2,937) — both of which are abundant elsewhere too (`CD4+ T cells` is the largest label in the atlas at 11,011 cells, 7,705 in train). Sketching within that batch reduces redundancy where it is genuinely redundant.
- **lung** — `Macrophage` is 7,492 cells across 15 batches; sketching within `(batch, Macrophage)` is defensible. Do **not** sketch the drop-seq batches (`B1`-`B4`), which are already the sparse, shallow, isolated-label-bearing part of the design.
- **pancreas** — least attractive. Training is 11,472 cells and the 25% retention floor is 2,868; `alpha` and `beta` are the only labels dense enough to sketch, and they are the shared backbone every corrector needs. Screening sketch-selected extremes for low quality is *impossible* here because pancreas ships no QC column — a documented limitation of applying this lever to that dataset.
- **All three** — build the sketch in a train-only PCA of the masked matrix; do not use the evaluation embedding, and do not use `cell_type` as the stratifier if you intend to claim the selection is label-free (see lever 16).

## Procedure
1. On the training cells only, inspect density in a train-only PCA space of the masked matrix, sketch inclusion frequencies, batch/type representation, and stability over fixed seeds.
2. Select a deterministic geometric sketch **within batches**, with a fixed seed and ties broken by stable cell ID.
3. Enforce rare-state and support floors *after* sketching; record the original and retained density distributions.
4. Prefer coverage-based re-weighting at roughly constant size (downsampling dense regions) over aggressive compression; if reducing, reduce only the densest batch.
5. Compare selection Jaccard and metric stability across prespecified subsamples before keeping.

## Validation checks
- **Keep if** comparable scores are achieved with fewer cells, or rare-state coverage improves without instability.
- **Revert if** sketching selects technical extremes, breaks shared anchors, or changes materially across seeds.

## Failure modes
- Global uniform sampling misses rare states; pure geometric sketches overselect QC outliers; and aggressive compression measurably costs the correctors (`combat` about -0.08 at 1% retention).

## Evidence / sources
- Hie, Cho, DeMeo, Bryson & Berger, *Cell Systems* 8:483-493, 2019, https://doi.org/10.1016/j.cels.2019.05.003 (geometric sketching; plaid covering, rare-state preservation).
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (the metric panel a sketch must be validated against, especially the isolated-label components).
