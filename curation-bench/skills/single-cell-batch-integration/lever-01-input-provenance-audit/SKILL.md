# Lever 1 — Input-layer and provenance audit  (Core)

## One-line decision
Use this lever when counts look noninteger, library sizes are inconsistent across source studies, or a count-dependent diagnostic behaves implausibly — classify each batch's representation and disable any downstream diagnostic whose assumptions that representation fails.

## Lever metadata
- **Group**: A — Representation and features
- **Strength**: Core
- **Acts on**: `uns['schema']['count_audit']` (per-batch noninteger fractions), the configured `--layer` (sparsity/dtype/range, integer fraction), `layers['counts']` and `X` library-size distributions, `obs['size_factors']`, and the source-study metadata — read on training cells only. Sets no genes and drops no rows.
- **Evidence quality**: correctness precondition, not a benchmarked accuracy lever — the claim that mixed representations invalidate count models is definitional, and the specific mixture here is *measured* and recorded in `uns['schema']['count_audit']`. Treat as a gate on other levers, not a source of score.

## What the agent does
Establishes, per batch, what the numbers in the configured `--layer` actually are — raw integer counts, count-like estimates, length-normalized RPKM/TPM, size-factor-normalized values, log-transformed values, or unknown — and then **disables every downstream diagnostic whose statistical assumptions that representation fails**. The output is **not a change to the matrix** (the matrix is immutable) and **not a change to rows or genes**: it is a documented classification of each batch as raw / count-like / normalized / unknown, a list of levers that are now off-limits with a safe alternative documented, and a `--layer` choice held fixed across every compared iteration.

## The biology, explained
An algorithm's assumptions attach to a *representation*, not to a slot name. A negative binomial or multinomial model is a statement about a counting process: molecules captured with some probability. RPKM divides by transcript length and by depth, so it is a ratio, not a count; its zeros are not the same objects as a count matrix's zeros, and its variance-mean relationship is different. Full-length protocols (SMART-seq2, SMARTer, Fluidigm C1) do not use UMIs at all, so even their "counts" are read counts subject to amplification bias. Rounding produces integers without restoring a count-generating process. Meanwhile a *global* library-size statistic computed over a mixed matrix is comparing molecules in one batch to length-normalized ratios in another.

## Why it improves the training data / prediction
Two mechanisms. First, it prevents *fabricated batch structure*: applying a count model, a Pearson-residual transform, or a depth-based QC threshold across incomparable representations creates a systematic per-batch artifact that the integrator will then dutifully learn or fail to remove. Second, it fixes the comparison series: `--layer`, once chosen, is part of the frozen recipe, and a run on a different layer is not comparable to its own baseline. **Evidence strength:** this is not a benchmarked accuracy lever; it is a correctness precondition. The claim that mixed representations invalidate count models is definitional, and the specific mixture in this package is *measured* and recorded in `uns['schema']['count_audit']`. Treat this lever as a gate on other levers rather than as a source of score.

## Use when
- Counts look noninteger, library sizes are inconsistent across source studies, or a count-dependent diagnostic behaves implausibly.

## Do not use when / cautions
- This is a diagnostic/no-op lever: it never changes rows or genes. Its only outputs are a classification, a `--layer` decision, and a list of disabled diagnostics.
- **Revert if** the action merely changes terminology, mixes incomparable representations, or assumes pancreas `counts` are uniformly raw UMIs.
- Do not convert normalized RPKM back to pseudo-counts, and do not apply a count model to unknown values — either fabricates batch structure. Rounding produces integers without restoring a count process.
- `uns['schema']['allow_count_models']` is `false` on all three datasets, so `--layer counts` is refused; do not infer count eligibility from the layer's name.

## Applies to (per dataset)
- **pancreas** — highest risk, and the reason this lever is Core. `layers['counts']` carries noninteger values among nonzero entries in **4 of 9 batches**: `celseq` (100%), `celseq2` (100%), `smarter` (99.99%, = Xin et al. RPKM), `fluidigmc1` (57%) — 5,419 cells, 3,791 of them training cells. Median counts row sums span 4,645 to 1,274,876 (274x). `obs['size_factors']` is the only depth-related column and it is a *scran pooled* size factor from the upstream normalization, not a raw library size. `X` is log-scale (max 13.0) and its row sums are not constant.
- **lung** — `counts` is noninteger in all twelve 10x batches (`1`-`6`, `A1`-`A6`) and integer only in the four drop-seq batches (`B1`-`B4`). `obs['nUMI']` and `obs['nGene']` are source-provided full-transcriptome QC and are the correct depth handles; do not derive depth from `X`.
- **immune** — `counts` is noninteger only in `Villani` (99.0%), which is exactly the `data_type == 'TPM'` batch. `obs['n_counts']`/`obs['n_genes']` are the depth handles, with `n_counts` NaN on all `Villani` cells.
- **All three** — `uns['schema']['allow_count_models']` is `false`, so `--layer counts` is refused by the runner. Do not infer count eligibility from the layer's name.

## Procedure
1. On the training cells only, read `uns['schema']['count_audit']` (per-batch noninteger fractions), plus layer sparsity/dtype/range, integer fraction, library-size distributions, and source study.
2. Classify each batch's representation as raw, count-like, normalized, or unknown. Keep the matrix unchanged.
3. Disable any curation diagnostic whose assumptions fail on that representation, and document a safe alternative for each.
4. Choose `--layer` and hold it fixed across the whole comparison series.

## Validation checks
- **Keep if** the resulting selection is reproducible and avoids representation-dependent batch separation without reducing biological metrics.
- **Revert if** the action merely changes terminology, mixes incomparable representations, or assumes pancreas `counts` are uniformly raw UMIs.

## Failure modes
- Converting normalized RPKM back to pseudo-counts, or applying a count model to unknown values, creates artificial batch structure. Rounding produces integers without restoring a count process.

## Evidence / sources
- [scIB pancreas preprocessing record](https://raw.githubusercontent.com/theislab/scib-reproducibility/main/notebooks/data_preprocessing/pancreas/README.md) — documents the six sources and that the Xin/SMARTer source is normalized RPKM and was excluded from joint normalization.
- Xin et al., *Cell Metabolism* 24:608-615, 2016, https://doi.org/10.1016/j.cmet.2016.08.018 (GSE81608; 1,492 islet cells; RPKM).
- Lun, Bach & Marioni, *Genome Biology* 17:75, 2016, https://doi.org/10.1186/s13059-016-0947-7 (pooled size factors — what `obs['size_factors']` records).
- Heumos et al., *Nat Rev Genet* 24:550-572, 2023, https://doi.org/10.1038/s41576-023-00586-w (normalization chapter).
