# Lever 6 — Nested donor, study, protocol, and technology balancing  (Core)

## One-line decision
Use this lever when `batch` is a coarse field but donors or protocols are nested inside it, or a study dominates a biological state — apply a hierarchical deterministic cap to the *actual* dominant axis (protocol / chemistry / study) rather than balancing the top-level batch key alone, exempting groups that are the only support for a biological state.

## Lever metadata
- **Group**: B — Batch and sample composition
- **Strength**: Core
- **Acts on**: contingency tables among batch, donor, study, protocol, chemistry, tissue/location, and cell type; identify structural zeros before selecting anything (train only); removes training cells only (row-drop) — no relabeling or merging of batches, no matrix rewrite
- **Evidence quality**: documented-and-verified nesting, unbenchmarked-as-score (the nesting is documented in the source preprocessing records and is verified here in the shipped files; that hierarchical balancing improves the score is a plausible extension of the composition evidence, not a published result)

## What the agent does
Builds contingency tables among `batch` and every other design field, identifies structural zeros, and applies a **hierarchical** deterministic cap — e.g. within `(study, chemistry, batch, broad cell type)` — rather than balancing the top-level batch key alone. Concretely: downsample overrepresented nested groups with a deterministic hierarchical rule; **preserve groups that are the only support for a biological state**. Do not attempt to equalize every cross-product.

## The biology, explained
The canonical `batch` key is an *evaluation definition*, not a complete causal model of the experiment. A donor is nested in a study; a study used one chemistry; a chemistry implies a depth and a gene-detection profile; a tissue determines which cell types can exist at all. Balancing only the top level leaves those hidden axes untouched, and equalizing every cross-product at once is impossible — sparse factorial cells force you to discard most of the data.

## Why it improves the training data / prediction
When a nested factor is the real driver, the top-level balance is cosmetic: you can equalize batch totals while leaving one chemistry contributing 80% of the cells, and the reference geometry is still that chemistry's geometry. Correcting the *actual* dominant axis is what makes `pcr_comparison` and `ilisi` move for a reason rather than by luck. **Evidence strength:** the nesting is documented in the source preprocessing records and is *verified here in the shipped files*; that hierarchical balancing improves the score is a plausible extension of the composition evidence, not a published result. Large selective loss from one tissue or location is a warning sign that the lever is deleting biology.

## Use when
- `batch` is a coarse field but donors or protocols are nested inside it.
- A study dominates a biological state.

## Do not use when / cautions
- Balancing only the top-level batch key leaves hidden study/donor effects; balancing every column independently creates severe sparsity.
- Revert if balancing removes the only valid examples of a type or pretends nested biology is technical noise.
- Large selective loss from one tissue or location is a warning sign that the lever is deleting biology.

## Applies to (per dataset)
- **pancreas** — **inapplicable.** There are no nested design fields at all: `obs` carries only `tech` (= `batch`), `celltype`, `size_factors`, `source_cell_id` and the harmonized columns. There is nothing to balance below the batch key. (Note the batch key itself is a *mixture* of levels — `inDrop1`-`inDrop4` are four donors of one study, the rest are one study each — see lever 18.)
- **lung** — the richest case, and the nesting is exact for five of the six design fields: `donor` **is** `batch` (identical strings, 16 = 16), and `protocol` (2 levels), `source_dataset` (3), `location` (4), `sampling_method` (2) and `patientGroup` (2 plus missing on `B1`-`B4`) are each perfectly nested inside batch. **`sanger_type` (3 levels) is *not* nested** — it varies within the 10x batches, so it is a covariate to stratify on, not an axis to balance batches over. `1`-`6` = 10x/Transplant/Parenchyma, `A1`-`A6` = 10x/Biopsy/Ctrl, `B1`-`B4` = drop-seq. Because the nesting is perfect, "balancing protocol" is exactly "choosing how many of the 12 10x batches to keep relative to the 4 drop-seq batches" — and the drop-seq batches hold all of the `Type 1` cells, so the balance is directly a trade against an isolated label.
- **immune** — `batch` -> `study` (5) -> `chemistry` (4) and `tissue` (2). `Bone_Marrow` is `Oetjen_A/P/U` only, and those three batches are the only source of the entire progenitor compartment. `data_type` is `TPM` for `Villani` alone. **`sample_ID` is a five-level recoding of `study` and adds no information; `species` is constant (`Human`) and adds none either** — do not build a cross-tab on them and report it as structure.

## Procedure
1. On the **TRAIN split only**, build contingency tables among `batch` and every other design field; identify structural zeros before selecting anything.
2. Determine the *actual* dominant axis (protocol / chemistry / study), which may not be the top-level batch marginal.
3. Apply a deterministic **hierarchical** cap — e.g. within `(study, chemistry, batch, broad cell type)` — downsampling overrepresented nested groups; do not attempt to equalize every cross-product.
4. Exempt any group that is the only support for a biological state (e.g. the drop-seq batches carrying `Type 1`, the Oetjen bone-marrow batches carrying the progenitors).
5. A/B against the uncurated reference at matched model/layer/seed; confirm rare-state coverage is preserved and keep only if the gain exceeds `repeatability_band`.

## Validation checks
- **Keep if:** no source group dominates the training geometry and rare-state coverage is preserved.
- **Revert if:** balancing removes the only valid examples of a type or pretends nested biology is technical noise.
- Confirm every floor in `configs/datasets.json` `curated_artifact` is met with real margin (≥25% retained, ≥10 cells/batch, ≥5 cells/cell_type).

## Failure modes
- Balancing only the top-level batch key leaves hidden study/donor effects; balancing every column independently creates severe sparsity.

## Evidence / sources
- [scIB lung preprocessing record](https://raw.githubusercontent.com/theislab/scib-reproducibility/main/notebooks/data_preprocessing/lung/README.md) and [scIB immune preprocessing record](https://raw.githubusercontent.com/theislab/scib-reproducibility/main/notebooks/data_preprocessing/immune_cells/README.md).
- Vieira Braga et al., *Nat Med* 25:1153-1163, 2019, https://doi.org/10.1038/s41591-019-0468-5 (the lung design: donors, protocols, sampling locations).
- Oetjen et al., *JCI Insight* 3:e124928, 2018, https://doi.org/10.1172/jci.insight.124928 (the bone-marrow samples); Villani et al., *Science* 356:eaah4573, 2017, https://doi.org/10.1126/science.aah4573 (the Smart-seq2 batch); Freytag et al., *F1000Research* 7:1297, 2018, https://doi.org/10.12688/f1000research.15809.1; Sun et al., *Nature Communications* 10:1649, 2019, https://doi.org/10.1038/s41467-019-09639-3 (the four `Sun_sample*` batches).
