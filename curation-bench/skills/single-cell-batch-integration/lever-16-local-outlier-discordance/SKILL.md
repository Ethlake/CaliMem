# Lever 16 — Local outlier and label-discordance handling  (Established)

## One-line decision
Use this lever when isolated cells disagree with their local train neighbourhood or form long technical bridges — remove only cells that are **jointly** extreme by label discordance, local distance, and QC evidence, with all thresholds learned on train.

## Lever metadata
- **Group**: D — Geometry and biological coverage
- **Strength**: Established
- **Acts on**: batch-conditioned neighbour-label agreement, local distance, marker coherence, and QC abnormality, checked across several fixed neighbourhood sizes; `cell_type` may be read for *training* cells. Drops jointly-extreme training rows only; sets no genes — and a label-derived quantity must never enter `var['curation_selected']`.
- **Evidence quality**: conservative annotation/QC triage, bounded by the no-label-to-model protocol and by the full scIB metric panel; there is no published result that label-discordance cleaning improves integration. The dominant risk is that it inflates label-aware metrics by construction.

## What the agent does
Removes only cells that are **jointly extreme** by several train-only signals — large local distance to their neighbourhood, disagreement with their neighbours' labels, QC abnormality, and absence of coherent markers — checked across several fixed neighbourhood sizes, with **every threshold learned on train**. Never use validation/test neighbourhoods. `cell_type` may be read for training cells, but a label-derived quantity must never be copied into `var['curation_selected']` or used to select features.

## The biology, explained
An isolated cell carrying an annotation that disagrees with its neighbours can be a label error, a damaged cell, a doublet, a genuinely rare state, or a valid transition between two types. Neighbour disagreement alone cannot distinguish these. And using labels aggressively converts an unsupervised integration benchmark into supervised metric optimization: "purifying" the training labels shapes the embedding toward the exact partition that `ari`, `nmi` and `label_asw` reward.

## Why it improves the training data / prediction
Removing genuine annotation errors and damaged cells should tighten each type's neighbourhood and improve `graph_connectivity` and `clisi`. **Evidence strength:** this is conservative annotation/QC triage, bounded by the no-label-to-model protocol and by the full scIB metric panel; there is no published result that label-discordance cleaning improves integration. The dominant risk is that it inflates label-aware metrics by construction.

## Use when
- Isolated cells disagree with their local train neighbourhood or form long technical bridges.

## Do not use when / cautions
- **Revert if** removal simply purifies labels using a possibly incorrect annotation, or deletes novel states.
- Label-aware cleaning turns the benchmark into label leakage and artificially inflates ARI/NMI.
- Do not "clean" a label that is *defined* as intermediate (immune `NKT cells`; lung within-lineage splits) — a neighbour-vote rule flags them systematically.
- `cell_type` may be read for training cells (it cannot leak to a model — `IntegrationInput` carries only `X`, `batch`, `obs_names`, `var_names`), but a label-derived quantity must never enter `var['curation_selected']` or a feature-selection rule; nothing in the code blocks that path.

## Applies to (per dataset)
- **All three** — `cell_type` **is** present in the curated artifact's `obs` (it is immutable canonical metadata and the validator requires it), and you may read it for *training* cells. It is structurally impossible to leak it to a model: `IntegrationInput` carries only `X`, `batch`, `obs_names`, `var_names`, and the runner passes evaluation labels to the scorer alone. But a label-derived quantity must never be copied into `var['curation_selected']` or used to select features — that is the forbidden path, and it is not blocked by any code.
- **pancreas** — highest annotation risk. The four endocrine types are transcriptionally adjacent, and the labels arrive from two separately pre-annotated upstream collections covering six studies (four datasets from the Satija-lab Seurat collection, two from the Hemberg-lab collection), so annotation criteria are not guaranteed identical across batches; `t_cell` (5 train cells) and `schwann` (17) are small enough that a single discordant cell is a large fraction of the label. Removal here is almost never worth it.
- **lung** — `Basal 1` vs `Basal 2` and `Neutrophil_CD14_high` vs `Neutrophils_IL1R2` are within-lineage splits whose boundary cells will look discordant by construction.
- **immune** — `NKT cells` sit between `CD8+ T cells` and `NK cells` by definition (2,745 cells), so a neighbour-vote rule will flag them systematically. Do not "clean" a label that is defined as intermediate.

## Procedure
1. On the **TRAIN split only**, compute batch-conditioned neighbour-label agreement, local distance, marker coherence, and QC evidence across several fixed neighbourhood sizes.
2. Learn all thresholds on train; never use validation/test neighbourhoods.
3. Remove only cells that are **jointly** extreme by label discordance, local distance, and QC evidence — not by any single signal.
4. Keep any label defined as intermediate (e.g. `NKT cells`) and any label too small to survive removal (`t_cell`, `schwann`).
5. Never copy a label-derived quantity into `var['curation_selected']` or a feature-selection rule.

## Validation checks
- **Keep if** clustering agreement and connectivity improve while rare and transitional populations remain.
- **Revert if** removal simply purifies labels using a possibly incorrect annotation, or deletes novel states.

## Failure modes
- Label-aware cleaning turns the benchmark into label leakage and artificially inflates ARI/NMI.

## Evidence / sources
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (multi-metric, label-isolation design; why a single label-aware metric cannot certify an embedding).
- Heumos et al., *Nat Rev Genet* 24:550-572, 2023, https://doi.org/10.1038/s41576-023-00586-w (annotation is uncertain and hierarchical; treat labels as noisy).
