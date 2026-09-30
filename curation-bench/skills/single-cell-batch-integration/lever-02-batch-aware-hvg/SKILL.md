# Lever 2 — Batch-aware highly variable gene selection  (Core)

## One-line decision
Use this lever when PCA is dominated by genes variable in one large batch, or stable biology is lost in a global ranking — replace the default panel with a train-derived batch-aware `var['curation_selected']` mask.

## Lever metadata
- **Group**: A — Representation and features
- **Strength**: Core
- **Acts on** (feature-mask lever — sets `var['curation_selected']`, drops no rows): the shipped train-only `var` statistics `train_mean`, `train_variance`, `train_n_cells` (**do not recompute them**); per-batch mean/variance ranks computed on the training rows of each batch; the number of batches in which each gene is variable; stability across deterministic train subsamples. The default it replaces is `var['highly_variable']`.
- **Evidence quality**: scIB demonstrates *that* HVG selection materially changes integration outcomes and that the effect is preprocessing- and method-dependent; *which* rule is best is not settled. Treat a specific batch-aware rule as a hypothesis to test once, not a knob to sweep.

## What the agent does
Replaces the default gene panel with a train-derived batch-aware one, written as `var['curation_selected']` and activated with `--features curated`. This is a **feature-mask lever: it sets one boolean gene mask and does not drop training cells.** The default it replaces is `var['highly_variable']`: the top 2,000 genes by `hvg_score = train_variance / max(train_mean, 1e-8)`, a variance-to-mean **dispersion** computed on *training cells only* from log-scale `X`, with ties broken by gene name (see `data/prepare_data.py`). The three statistics behind it — **`var['train_mean']`, `var['train_variance']`, `var['train_n_cells']`** — **already ship, already train-only**. Do not recompute them from the full matrix; that would be both wasteful and, if you accidentally included evaluation rows, a leak. A batch-aware rule instead computes *comparable per-batch* rankings on train and combines them (union/intersection frequency across batch-local HVG lists — genes variable in at least `m` batches, or a capped union ranked by recurrence and a robust effect size) with the budget and tie-break fixed in advance. Mask size must land in `[3, 2000]`; the ceiling is the canonical panel size, so a wider mask would change the frozen recipe rather than the data.

## The biology, explained
Feature selection is not a preprocessing detail here — it *is* the geometry. A global variance ranking is dominated by whichever batch contributes the most cells and by any gene whose technical mean and variance differ across protocols (length-normalized batches shift long genes; shallow batches inflate the zero fraction). Conversely a strict *intersection* of per-batch HVG lists selects generic housekeeping variation and deletes any marker that is genuinely variable in only one rare population — which on these atlases is precisely the biology the isolated-label metrics score.

## Why it improves the training data / prediction
The mask determines the reference PCA basis, hence every distance, every neighbour, every cluster, and (for the neural models) the input space the encoder learns from. Selecting genes that vary *across biology within each batch*, rather than *across batches*, gives the corrector a geometry in which the batch effect is a smaller share of total variance to begin with — which is the same thing `pcr_comparison` measures. **Evidence strength:** scIB reports that HVG selection materially changes integration outcomes and that the effect is preprocessing-dependent and method-dependent — i.e. *that* it matters is demonstrated; *which* rule is best is not settled. Treat a specific batch-aware rule as a hypothesis to test once, not a knob to sweep. A measured warning specific to this package: `hvg_score` is a dispersion on **log-transformed** data, where variance-to-mean is strongly inflated for low-mean, rarely-detected genes. Median detection of the 2,000 selected genes is 1.6% (pancreas) / 2.0% (lung) / 4.6% (immune) of training cells; overlap with a top-2,000-by-`train_variance` panel is only **91/2000** (pancreas), 252/2000 (lung), 425/2000 (immune). The panel **omits** `INS`, `GCG`, `SST`, `TTR` on pancreas and `CD3D`, `CD8A`, `MS4A1`, `NKG7`, `IL7R`, `CD79A`, `CD34`, `GATA1` on immune. This is a genuinely weak default, which is why lever 2 has real headroom — a plain `train_variance` re-ranking is a legitimate, cheap, fully train-derived first hypothesis.

## Use when
- PCA is dominated by genes variable in one large batch, or stable biology is lost in a global ranking.

## Do not use when / cautions
- This is a feature-mask lever — it acts only via `var['curation_selected']`; it does not remove training cells.
- **Revert if** it selects batch markers, depends on evaluation labels, or rare-cell markers disappear.
- Do not recompute `train_mean`/`train_variance`/`train_n_cells` from the full matrix — including evaluation rows would leak; the shipped values are already train-only.
- A global HVG list overweights the largest batch; a strict intersection deletes legitimate batch-specific or rare-state biology.

## Applies to (per dataset)
- **pancreas** — the strongest case. 57 of the 2,000 default genes are detected in **exactly one** training batch and 146 in two or fewer; only 1,095 are detected in all nine. With `smarter` contributing only endocrine cells, a per-batch ranking there is a ranking over four cell types.
- **lung** — the default panel is much better behaved across batches (3 genes in <= 2 batches, 0 in one), so the win here is about *what kind* of variation is selected (`SFTPC` tops both dispersion and variance rankings) rather than about batch specificity. Note 11 of the 12 immunoglobulin-matching genes are in the panel — real plasma/B-cell biology, not noise.
- **immune** — 0 genes restricted to <= 2 batches, so batch-specificity is not the failure mode; low-detection selection is. `HBB`, `HBA1`, `HBA2` are all in the panel and are the only markers the erythroid isolated labels have.
- **All three** — compute per-batch statistics from `X` restricted to the *training* rows of each batch; assess stability by deterministic subsampling with a fixed seed, and record the mask hash (the runner reports `feature_mask_hash` and `feature_overlap_with_canonical_hvg`).

## Procedure
1. Read the shipped train-only `var['train_mean']`, `var['train_variance']`, `var['train_n_cells']` — do not recompute them.
2. Compute comparable per-batch mean/variance ranks on the training rows of each batch, and count the batches in which each gene is variable.
3. Combine into a declared batch-aware rule (union/intersection frequency across batch-local HVG lists), capped to the frozen 3-2,000 budget with the tie-break fixed in advance.
4. Assess stability across deterministic train subsamples with a fixed seed.
5. Set `var['curation_selected']` and run with `--features curated`; record the mask hash and overlap with the canonical HVG panel.

## Validation checks
- **Keep if** biological conservation and isolated-label metrics improve without a batch-score collapse, and the selected set is stable across subsamples.
- **Revert if** it selects batch markers, depends on evaluation labels, or rare-cell markers disappear.

## Failure modes
- A global HVG list overweights the largest batch; a strict intersection deletes legitimate batch-specific or rare-state biology.

## Evidence / sources
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (HVG selection changes integration outcomes; preprocessing-dependent trade-offs).
- Heumos et al., *Nat Rev Genet* 24:550-572, 2023, https://doi.org/10.1038/s41576-023-00586-w (feature-selection chapter).
- Hafemeister & Satija, *Genome Biology* 20:296, 2019, https://doi.org/10.1186/s13059-019-1874-1, and Lause, Berens & Kobak, *Genome Biology* 22:258, 2021, https://doi.org/10.1186/s13059-021-02451-7 — why a mean-corrected criterion beats a raw dispersion, and why dispersion on log data over-selects low-abundance genes.
