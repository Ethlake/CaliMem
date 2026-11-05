# Dataset provenance and why each one is here

Three atlases. All three are **the scIB benchmark files themselves**, not reconstructions of
them: `prepare_data.py` reads the exact objects published with Luecken et al., *Nature
Methods* 19:41–50 (2022) and harmonizes their column names without touching the expression
matrix, the batch assignment, or the labels.

That is the inclusion rule, and it is the whole rationale: **a curation benchmark inherits
the credibility of its data.** This package holds the model, the recipe and the metrics
frozen and lets an agent vary the training data — so if the atlases were bespoke, a score
would measure a curation against a target nobody else recognises. Using the scIB tasks
verbatim means the biology, the batch structure and the label vocabulary have already been
reviewed, reused and argued over by the field for years.

| alias | source file (scIB) | cells × genes | batches | cell types | train / val / test |
|---|---|---:|---:|---:|---|
| `pancreas` | `human_pancreas_norm_complexBatch.h5ad` | 16,382 × 19,093 | 9 | 14 | 11,472 / 2,455 / 2,455 |
| `lung` | `Lung_atlas_public.h5ad` | 32,472 × 15,148 | 16 | 17 | 22,732 / 4,870 / 4,870 |
| `immune` | `Immune_ALL_human.h5ad` | 33,506 × 12,303 | 10 | 16 | 23,454 / 5,026 / 5,026 |

Acquisition and checksums: [`manifest.json`](manifest.json), which records the source URL and
SHA-256 of every file. Column
contract: [`FORMAT.md`](FORMAT.md).

---

## Adoption evidence

Each dataset is kept because it is **well-recognised and well-adopted in this specific
task**, not merely because it is public single-cell data.

### `pancreas` — the canonical integration stress test

Nine technologies (`celseq`, `celseq2`, `fluidigmc1`, `inDrop1`–`4`, `smarter`, `smartseq2`)
across six source studies: Baron (GSE84133), Muraro (GSE85241), Grün (GSE81076), Lawlor
(GSE86469), Segerstolpe (E-MTAB-5061), Xin (GSE81608).

**Why it is adopted.** This is *the* pancreas integration task — an scIB benchmark task,
reused by Tran et al. (*Genome Biology* 21:12, 2020), the scArches and Symphony papers, and
the Open Problems batch-integration task. Its appeal is structural: the batch axis is
*technology*, spanning plate-based full-length protocols and droplet protocols, so the batch
effect is large, real, and not confounded with a single lab's handling.

**What makes it hard, and why that is the point.** One source study (Xin) profiled *only*
endocrine cells — 1,492 alpha/beta/delta/gamma cells and nothing else. Every other batch
contains acinar and ductal cells. That structural zero is the classic
"non-identical cell types across batches" scenario, and it punishes any correction that
assumes batches are compositionally interchangeable.

**One caveat we state rather than hide.** `isolated_label_f1` is `null` on this dataset:
every label appears in the same number of batches, so scIB's isolated-label rule selects an
empty set. It is reported as `null` and excluded from `metric_coverage`, never imputed.

### `lung` — the QC trap

Sixteen batches from three source cohorts, 17 cell types including several rare epithelial
populations.

**Why it is adopted.** An scIB benchmark task and a standard reference-mapping target.

**Why it earns its slot beyond that.** It is the package's most instructive cautionary
example for a *curation* agent specifically, and no other shipped dataset produces this
failure. Median `nUMI` is 4,716–13,586 in the twelve 10x batches and **551–645** in the four
drop-seq batches. A global `nUMI < 1000` filter — an entirely ordinary-looking QC step —
removes **4,881 cells, 100% of them drop-seq**, including **233 of the 296 `Type 1` cells**,
an isolated label. A curation agent that applies textbook QC without checking its
per-batch incidence will silently delete a technology here, and the guards are what catch it.

### `immune` — the trajectory case

Ten batches of human blood and bone marrow (`10X`, `Freytag`, `Oetjen_A/P/U`,
`Sun_sample1–4`, `Villani`), 16 cell types.

**Why it is adopted.** An scIB benchmark task, and the canonical example in that paper for
*trajectory conservation*: erythroid maturation is a continuum rather than a set of discrete
clusters, so a correction that over-mixes destroys a real biological gradient rather than a
technical one.

**Why three atlases and not one.** The `dann` model was tuned to a peak on pancreas during
development and it made lung *worse* — `bio_score` collapsed 0.693 → 0.564. That was only
visible because a recipe has to clear all three. A single-atlas benchmark would have shipped
that recipe. (`dann` itself was later cut on adoption grounds; the measurement is why the
three-dataset rule exists.)

---

## Why the split is a scientific unit, not a convenience

Every dataset is split **stratified-randomly within `(batch, cell_type)`**, with a fixed seed
(`20250805`) and ratios 0.70 / 0.15 / 0.15 recorded in `configs/datasets.json`.

This is deliberately *not* the whole-batch holdout used by the sibling cell-type annotation
package, and the difference is forced by the task rather than chosen for convenience:

- This task is **inductive reference mapping** — `fit(reference)` then `transform(query)`.
  The query cells must come from batches the reference has seen, because the whole object
  being measured is how well a curated reference supports mapping *into its own coordinate
  system*. Holding out a whole batch would ask a different question (unseen-batch
  generalisation) and would make `ilisi` uninterpretable, since the held-out batch has no
  reference counterpart to mix with.
- Stratifying within `(batch, cell_type)` keeps every batch and every label represented on
  both sides, so the evaluation cohort's composition is fixed and identical across every
  curation being compared. That is what makes two curations comparable at all.

`stable_splits` in `prepare_data.py` additionally falls back to label-level stratification
where a `(batch, cell_type)` cell is too small to split three ways — this is what rescues
pancreas's `t_cell` population and keeps all 14 labels scored rather than 13.

The evaluation rows are immutable. A curation may only change the **training** artifact;
`data/validate.py` rejects any curated file that touches an evaluation row, and the runner
records `eval_ids_hash` in every result so a changed cohort is detectable after the fact.
