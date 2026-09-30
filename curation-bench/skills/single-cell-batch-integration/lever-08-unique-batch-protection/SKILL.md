# Lever 8 — Unique-batch biology protection and confounding audit  (Core)

## One-line decision
Use this lever when a cell type, state, tissue, disease group, or sampling location occurs in one or few batches — protect those cells from generic balancing/removal, mark truly non-identifiable contrasts as confounded, and evaluate them through isolated-label safeguards rather than forcing mixing.

## Lever metadata
- **Group**: B — Batch and sample composition
- **Strength**: Core
- **Acts on**: batch-by-label tables, nested covariates, each label's batch entropy, and marker consistency; read `isolated_labels`, `isolated_label_f1_per_label` and `isolated_label_asw_per_label` from the runner JSON. Protective lever — restricts cell removal; no relabeling, no matrix rewrite
- **Evidence quality**: identifiability-grounded, directly-scored (the identifiability limitation is argued explicitly in scIB and is why the isolated-label metrics exist — 2 of the 6 `bio_score` terms, 20% of the headline — though those metrics are necessary but not infallible: annotations can be wrong and continuous states may have no label)

## What the agent does
Identifies biological states that occur in one or few batches, measures each label's spread across batches (its batch entropy) and its nested tissue/location/disease context, and then **protects** those cells from generic balancing, QC and outlier filters — while recording the contrast as non-identifiable rather than claiming it was corrected. Concretely: protect these cells from generic balancing/removal; mark truly non-identifiable contrasts as confounded and evaluate them through isolated-label safeguards rather than forcing mixing.

## The biology, explained
If a cell type appears in only one batch, the data do not identify whether its difference from everything else is technical, biological, or both. An aggressive method can "solve" the batch score by mapping it into an unrelated common state; an aggressive curation can achieve the same by deleting it. Neither is a correction. This is not a solvable estimation problem — it is a design property.

## Why it improves the training data / prediction
The scored consequence is concrete: the frozen scorer defines **isolated labels** as the cell types present in the fewest batches, and both `isolated_label_f1` and `isolated_label_asw` are components of `bio_score` (2 of its 6 terms, i.e. 20% of the headline). Deleting or overcorrecting these labels moves the headline down through biology even as it moves `ilisi` up. Protecting them is therefore not just good practice; it is directly scored. **Evidence strength:** the identifiability limitation is argued explicitly in scIB and is the reason the isolated-label metrics exist. The isolated-label metrics are necessary but not infallible — annotations can be wrong and continuous states may have no label at all — so report the contingency tables alongside the score.

## Use when
- A cell type, state, tissue, disease group, or sampling location occurs in one or few batches.

## Do not use when / cautions
- When biology and batch are identical, no unsupervised method can know which difference to remove — and the two isolated-label metrics are 2 of the 6 `bio_score` terms, i.e. 20% of the headline.
- Revert if "protection" becomes a reason to retain obvious low-quality clusters or batch artifacts.
- Report the contingency tables alongside the score; the isolated-label metrics are necessary but not infallible.

## Applies to (per dataset)
- **immune** — the most severe confound in the package. All four labels isolated on `val` (`CD10+ B cells`, `Erythrocytes`, `Erythroid progenitors`, `Monocyte progenitors`) are present in exactly three training batches, and those three are always `Oetjen_A`, `Oetjen_P`, `Oetjen_U` — **the only `Bone_Marrow` batches**. Batch, study and tissue are perfectly aliased for the whole progenitor compartment: there is no PBMC observation of an erythroid progenitor anywhere in the data, so no unsupervised method can separate "bone marrow" from "Oetjen". `HSPCs` and `Plasma cells` are only marginally better (4 batches each).
- **lung** — `Type 1` occurs only in `B1`-`B4` (drop-seq), `Ionocytes` only in `A1`-`A6` (10x Biopsy), `Neutrophils_IL1R2` in six batches skewed to Transplant. Each is aliased with a protocol or a sampling location, and all three are isolated on `val`.
- **pancreas** — `t_cell` has **5 training cells** spread over `inDrop1`-`inDrop4` and is the isolated label on `val`. The validator's `min_cells_per_cell_type` floor of 5 therefore means **all five must be retained** (the "or all of them when the canonical group is smaller" clause resolves to 5). `schwann` (17 train cells) and `epsilon` (24) are the next most fragile.

## Procedure
1. On the **TRAIN split only**, build batch-by-label tables; compute each label's batch entropy and inspect its nested tissue/location/disease context and marker consistency.
2. Flag every biological state occurring in one or few batches; mark contrasts that are non-identifiable (biology perfectly aliased with batch/tissue) as confounded — do not claim they were corrected.
3. Protect the flagged cells from generic balancing, QC and outlier filters (levers 5, 6, 9-16); honor the `min_cells_per_cell_type` floor (e.g. retain all 5 pancreas `t_cell`).
4. Read `isolated_labels`, `isolated_label_f1_per_label` and `isolated_label_asw_per_label` from the runner JSON — per label, not only as means.
5. Report the contingency tables alongside the score; keep only if rare/unique structure survives without allowing avoidable technical separation elsewhere.

## Validation checks
- **Keep if:** rare/unique biological structure survives without allowing avoidable technical separation elsewhere.
- **Revert if:** "protection" becomes a reason to retain obvious low-quality clusters or batch artifacts.
- Check `isolated_label_f1` and `isolated_label_asw` **per label**, not only as means.

## Failure modes
- When biology and batch are identical, no unsupervised method can know which difference to remove — and the two isolated-label metrics are 2 of the 6 `bio_score` terms, i.e. 20% of the headline.

## Evidence / sources
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (batch/biology identifiability; the isolated-label metric design).
- Tran et al., *Genome Biology* 21:12, 2020, https://doi.org/10.1186/s13059-019-1850-9 (the "non-identical cell types" benchmark scenario).
- Buttner et al., *Nat Methods* 16:43-49, 2019, https://doi.org/10.1038/s41592-018-0254-1 (kBET; why a mixing statistic alone cannot certify a correction).
