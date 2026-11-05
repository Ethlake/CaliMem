# Lever D16 — Depth harmonization across domains
## One-line decision
Use this lever when the training reference and the (fixed, unseen) query sit at systematically different sequencing depths, and you can move the reference toward the query by **row selection alone**. It is genuinely live only on `pbmc_crossprotocol`, where training is deeper than every evaluation domain; elsewhere the gap is adverse or absent and the honest instantiation is to balance across sub-sources and record the gap.

## Lever metadata
- **Group**: D — Cell-level cleaning
- **Strength**: Established
- **Acts on**: `obs['ncounts']`, `obs['ngenes']`, `obs['protocol']`/`obs['batch']`, and the split map in `uns['schema']` (metadata — legal to read) — realized **only as row selection** (drop/keep training cells); `X` and every layer are frozen, so "downsample counts to a common depth" is not a value transform here.
- **Evidence quality**: The depth effect is demonstrated and quantified (Ding, Mereu on matched samples; Abdelaal on cross-platform degradation), but the training-side remedy is a heuristic with no annotation-specific benchmark, and on these files it is severely constrained.

## What the agent does
Reduces the systematic depth/complexity gap between the training reference and the (fixed, unseen) query domain, using training-side operations only. Options: (a) **select** training cells whose depth distribution overlaps the regime the query is known to occupy — the split map in `uns['schema']` tells you which protocols the query uses, which is metadata, not evaluation expression; (b) **balance** depth across training sub-sources so no one batch dominates the fitted scale; (c) **explicitly accept** the gap and record it, routing effort to the gene-mask axis instead. **What you may not do is transform the expression values**: `X` and every canonical layer are frozen, and the runner recomputes nothing — so "downsample counts to a common depth" is only realizable as *row selection*, not as value modification.

## The biology, explained
Sequencing depth determines which transcripts cross the detection threshold. A cell measured at 300 molecules and the same cell measured at 4,000 molecules produce very different vectors: the deeper one detects 3–4× more genes, and the genes it gains are the low-abundance ones — which include most transcription factors and many lineage-defining regulators. `log1p(CP10k)` normalization equalizes the *total*, but it cannot restore a gene that was never detected, so the sparsity pattern itself remains a protocol signature.

## Why it improves the training data / prediction
A linear decision function fitted on deep cells assigns weight to genes that are simply absent in shallow query cells; those features contribute zero, and the resulting score shift is systematic (all query cells move in the same direction), which both mis-classifies and mis-calibrates (§A4). Training on cells whose depth regime brackets the query's reduces that systematic shift. **Evidence strength: the depth effect is demonstrated and quantified; the training-side remedy is a heuristic with no annotation-specific benchmark, and on these files it is severely constrained.** Ding et al. and Mereu et al. both measured protocol-driven depth and sensitivity differences on matched samples; Abdelaal showed cross-platform annotation is where methods degrade. But the shipped depth structure often makes the lever unusable in the helpful direction: on `pancreas_crosstech` the training domain (inDrop, median ~5,000 values / ~1,900 genes) is the **shallowest** in the file and every evaluation domain is deeper — you cannot select training cells deeper than the deepest ones you have. On `pbmc_crossprotocol` the lever *is* live and points in a clear direction, because training (v2 median 1,878, v3 median 3,813) is deeper than every evaluation domain (inDrops 289, Drop-seq 844, Seq-Well 643): favouring v2 and the shallower tail of v3 moves the reference toward the query regime. Measure it; do not assume it.

## Use when
- The training reference and the (fixed, unseen) query sit at systematically different sequencing depths, and you can move the reference toward the query by row selection alone.

## Do not use when / cautions
- **Revert if** the selection thins a class or a source below its floor, or the validation-selected direction disagrees with the test protocols' depths.
- The shipped depth structure often makes the lever **unusable in the helpful direction**. On `pancreas_crosstech` the training domain is the **shallowest** in the file and every evaluation technology is deeper — you cannot select training cells deeper than the deepest you have; the honest instantiation is to balance across `inDrop1..4` and record the gap.
- The lever is **inert on `pbmc_open_set`**: train and evaluation are the same 10x run split within one group, so the depth distributions already coincide and any selection you make only shrinks the reference.
- You may **not** transform values: `X` and every layer are frozen, so "downsample counts to a common depth" is realizable only as row selection.


## Applies to (per dataset)
- **`pancreas_crosstech`** — the gap is one-directional and adverse; the honest instantiation is to *balance* depth across `inDrop1`–`inDrop4` and record the gap, not to pretend it can be closed.
- **`pbmc_crossprotocol`** — the live instance. Use `obs['protocol']` and `obs['ncounts']`/`obs['ngenes']`; the direction (train deeper than query) is unambiguous and is the same for validation and test, so a validation-selected choice is more likely to hold on test here than for most levers.
- **`pbmc_open_set`** — train and evaluation come from the same 10x run (the split is *within* one group, by label-stratified hashing), so the depth distributions match almost exactly: median `ncounts` 1,279 (train) / 1,270 (val) / 1,272 (test, known cells only). The lever is inert and any depth-based selection here is unmotivated. One footnote worth knowing rather than acting on: the full test median is 1,391 because the held-out CD4 population is slightly deeper than the retained known classes — a real property of the split, but not something you may measure or exploit, since it lives entirely in evaluation rows.

## Procedure
1. On the **TRAIN split only**, read the split map in `uns['schema']` (metadata) to establish which protocols/depths the query domain occupies — never inspect evaluation expression.
2. Compare per-source `obs['ncounts']`/`obs['ngenes']` distributions between training sub-sources and the query regime.
3. Choose one realization and ablate it as a single factor: (a) **select** training cells whose depth overlaps the query regime, (b) **balance** depth across training sub-sources, or (c) **explicitly accept** and record the gap (routing to the gene-mask axis). Realize any choice as **row selection only** — never a value transform.
4. Keep the selection within the §B8 per-class and per-source floors.
5. Validate before writing (S3); keep only if `by_group` macro F1 improves on the evaluation domains and calibration (§A4) does not degrade.

## Validation checks
- **Keep if** `by_group` macro F1 improves on the evaluation domains and calibration (§A4) does not degrade.
- **Revert if** the selection thins a class or a source below its floor, or the validation-selected direction disagrees with the test protocols' depths.

## Failure modes
- The shipped depth structure often makes the lever unusable in the helpful direction. On `pancreas_crosstech` the training domain is the **shallowest** in the file and every evaluation technology is deeper — you cannot select training cells deeper than the deepest you have; the honest instantiation is to balance across `inDrop1..4` and record the gap.
- The lever is genuinely live only on `pbmc_crossprotocol`, where training (v2 median 1,878 counts, v3 3,813) is deeper than every evaluation domain (`inDrops` 288.5, `Drop-seq` 844, `Seq-Well` 643), so favouring v2 and the shallower tail of v3 moves the reference toward the query.
- It is inert on `pbmc_open_set`: train and evaluation are the same 10x run split within one group, so the depth distributions already coincide and any selection you make only shrinks the reference.

## Evidence / sources
- Ding J, et al. 2020, **Nature Biotechnology** 38:737–746. https://doi.org/10.1038/s41587-020-0465-8
- Mereu E, et al. 2020, **Nature Biotechnology** 38:747–755. https://doi.org/10.1038/s41587-020-0469-4
- Ahlmann-Eltze C & Huber W 2023, *Comparison of transformations for single-cell RNA-seq data*, **Nature Methods** 20:665–672. https://doi.org/10.1038/s41592-023-01814-1 (what depth normalization does and does not fix; `log1p(CP10k)` as a strong default).
- Abdelaal T, et al. 2019, **Genome Biology** 20:194. https://doi.org/10.1186/s13059-019-1795-z
