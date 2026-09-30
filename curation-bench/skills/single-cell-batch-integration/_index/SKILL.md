# Single-Cell Batch Integration Curation — Lever Index & Knowledge Reference

The **action space and knowledge base** for curating single-cell batch-integration training
data. The integration model, its recipe, the held-out evaluation cohort, and the scIB metrics are
**frozen**; your only job is to curate a better **training reference** (the cells the model is fit
on) and, optionally, a better **gene mask**. That action space is **19 levers**, each a SKILL.md
card in this directory (`single-cell-batch-integration/`). This index is the hub: the strength
tags, the lever table (with links), how to ground an iteration, the three datasets, a biology
glossary pointer, and the invariants.

> Ported from the task's `agent_docs/prior_knowledge.md` (deep per-lever reference) and
> `curation_actions.md` (the lever action cards). Read the matching card **in full** before
> adapting a lever — the cards are the procedure, this index is the map.

## How to use these cards

- **Levers are references, not a closed menu.** An iteration can draw on one lever, a
  combination, an adaptation, or an action you derive yourself. Cite it as `basis` in
  `results.tsv` — a card's directory name, a combination, or `novel: <mechanism>`.
- **Read the chosen card in full** before editing `curate.py` — each card carries the deep
  rationale, the per-dataset instantiation, an honest evidence-strength statement, and citations.
- **The contract you curate for is inductive reference mapping.** The integrator is fit on your
  **curated training cells alone** (the *reference*) and the evaluation cells are projected out of
  sample. Every parameter — ComBat's per-batch shifts, Harmony's centroids, the encoder weights of
  `cvae`/`mmd`, the PCA basis — is estimated from exactly the cells you keep. **The reference is
  the model: destroying it destroys the score.** A query cell whose batch never appeared in the
  reference gets no correction.
- **`pca` is the unintegrated negative control, not a curation target.** Never use a `pca` run as
  the baseline for a corrected model — compare `harmony` to `harmony`, `cvae` to `cvae`.
- **Invariants:** operate on **TRAIN cells only**; your only two levers are *which cells you keep*
  and the *`var['curation_selected']` gene mask* (3–2000 genes). `X`, `layers['counts']`, every
  `obs` column, the rest of `var`, gene order, and `uns` are immutable (checked byte-for-byte,
  atol 1e-7). Do **not** rescale/clip/decontaminate/impute the matrix, oversample or duplicate
  cells, relabel or merge batches, or rename/reorder genes — such operations are usable only as
  *diagnostics that motivate a cell selection or a mask*. A label-derived quantity must never
  enter the gene mask. Support floors: **≥25%** of train retained, **≥10** cells per batch, **≥5**
  cells per cell type.

## Strength tags (evidence source, not a usefulness ranking)

The tag says where a lever's prior comes from, not how much it moves *your* score — which lever
matters is dataset- and model-specific, found empirically. Do not rank by tag.

- **Core** — directly controls the integration representation or the composition of the reference
  the model is fit on (Groups A, B); usually high leverage.
- **Established** — published, benchmarked single-cell QC / coverage methods (Groups C, D);
  effect size is dataset-dependent, and several are inapplicable to at least one atlas (the card
  says which).
- **Hygiene** — protects correctness and reproducibility (Group E); normally a permissive default
  rather than a score-tuning strategy.

## The 19-lever curation action set

| Group | # | Lever | Strength | Card |
|---|---|---|---|---|
| **A — Representation and features** | 1 | Input-layer and provenance audit | Core | [`lever-01-input-provenance-audit`](../lever-01-input-provenance-audit/SKILL.md) |
| | 2 | Batch-aware highly variable gene selection | Core | [`lever-02-batch-aware-hvg`](../lever-02-batch-aware-hvg/SKILL.md) |
| | 3 | Technical-gene exclusion | Core | [`lever-03-technical-gene-exclusion`](../lever-03-technical-gene-exclusion/SKILL.md) |
| | 4 | Scaling/clipping sensitivity and robust feature geometry | Core | [`lever-04-robust-feature-geometry`](../lever-04-robust-feature-geometry/SKILL.md) |
| **B — Batch and sample composition** | 5 | Batch-size balancing and downsampling | Core | [`lever-05-batch-size-balancing`](../lever-05-batch-size-balancing/SKILL.md) |
| | 6 | Nested donor, study, protocol, and technology balancing | Core | [`lever-06-nested-covariate-balancing`](../lever-06-nested-covariate-balancing/SKILL.md) |
| | 7 | Shared-anchor coverage across batches | Core | [`lever-07-shared-anchor-coverage`](../lever-07-shared-anchor-coverage/SKILL.md) |
| | 8 | Unique-batch biology protection and confounding audit | Core | [`lever-08-unique-batch-protection`](../lever-08-unique-batch-protection/SKILL.md) |
| **C — Cell and sample quality** | 9 | Within-batch robust library-size and detected-gene QC | Established | [`lever-09-library-size-qc`](../lever-09-library-size-qc/SKILL.md) |
| | 10 | Mitochondrial/ribosomal and stress outlier QC | Established | [`lever-10-mito-ribo-stress-qc`](../lever-10-mito-ribo-stress-qc/SKILL.md) |
| | 11 | Conservative batch-aware doublet removal | Established | [`lever-11-doublet-removal`](../lever-11-doublet-removal/SKILL.md) |
| | 12 | Ambient RNA, contamination, and failed-sample handling | Established | [`lever-12-ambient-contamination`](../lever-12-ambient-contamination/SKILL.md) |
| **D — Geometry and biological coverage** | 13 | Geometric sketch/core-set selection | Established | [`lever-13-geometric-sketch`](../lever-13-geometric-sketch/SKILL.md) |
| | 14 | Rare cell-type and state preservation | Established | [`lever-14-rare-celltype-preservation`](../lever-14-rare-celltype-preservation/SKILL.md) |
| | 15 | Continuous trajectory/state coverage | Established | [`lever-15-trajectory-coverage`](../lever-15-trajectory-coverage/SKILL.md) |
| | 16 | Local outlier and label-discordance handling | Established | [`lever-16-local-outlier-discordance`](../lever-16-local-outlier-discordance/SKILL.md) |
| **E — Identity, metadata, and stability hygiene** | 17 | Duplicate cell/barcode and gene-identity consistency | Hygiene | [`lever-17-duplicate-identity`](../lever-17-duplicate-identity/SKILL.md) |
| | 18 | Batch metadata and accidental-split audit | Hygiene | [`lever-18-batch-metadata-audit`](../lever-18-batch-metadata-audit/SKILL.md) |
| | 19 | Minimum support, determinism, and stability-aware selection | Hygiene | [`lever-19-minimum-support-stability`](../lever-19-minimum-support-stability/SKILL.md) |

## The three benchmark datasets

The harmonized `obs` exposes `batch` (the technical batch to mix) and `cell_type` (the biological
label, scorer-only); source columns are retained for diagnosis. `var['highly_variable']` is the
canonical top-2000 HVG panel.

- **pancreas** — 16,382 cells, **9 batches** (`tech`), **14 cell types**. Source batch/label
  `tech`/`celltype`; extra `size_factors`. `isolated_label_f1` is empty (no isolated labels).
- **lung** — 32,472 cells, **16 batches**, **17 cell types**. Source columns include `donor`,
  `dataset` (the real cohort covariate, at `source_dataset`), `protocol`, `location`,
  `sampling_method`, `patientGroup`, QC (`nGene`, `nUMI`, `percent.mito`).
- **immune** — 33,506 cells, **10 batches**, **16 cell types**. Source columns include
  `sample_ID`, `study`, `chemistry`, `tissue`, `n_counts`, `n_genes`, `mt_frac`, `dpt_pseudotime`.

Count models are disabled on all three (`layers['counts']` is not guaranteed integer). Splits are
70/15/15; you see the **train** cells only.

## Biology & measurement glossary

Every biological/measurement term (UMI, dropout, ambient RNA, doublet, LISI, ARI/NMI, PCR, graph
connectivity, isolated label, silhouette/ASW, pseudotime, …) is defined in the task's
`agent_docs/prior_knowledge.md` **"Biology & measurement glossary"** and **"Why the score needs a
collapse guard"** sections — read there for any term a card uses.

## Consolidated sources

Each card's **Evidence / sources** carries its own citations, copied from
`agent_docs/prior_knowledge.md`'s per-lever **Sources**; the full consolidated bibliography (scIB
benchmark + metric definitions, the four integration methods, reference-mapping, QC/feature
methods, dataset provenance) is in that file's **"Primary knowledge sources (consolidated)"**.
