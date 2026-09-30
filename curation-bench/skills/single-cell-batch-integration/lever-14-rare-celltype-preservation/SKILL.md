# Lever 14 — Rare cell-type and state preservation  (Established)

## One-line decision
Use this lever when isolated-label metrics are weak or another lever disproportionately removes rare groups — impose conservative floors, protect coherent rare neighbourhoods, and downsample common groups around them rather than duplicating rare cells.

## Lever metadata
- **Group**: D — Geometry and biological coverage
- **Strength**: Established
- **Acts on**: train counts per `(cell_type, batch)`, label batch entropy, local density, marker coherence, and retention after **every** proposed filter; the per-label isolated scores (`isolated_label_f1_per_label` / `isolated_label_asw_per_label`), not only their means. Protects rare training rows by downsampling common groups; sets no genes.
- **Evidence quality**: the rare-population behaviour of integration methods is a dedicated component of the scIB analysis, so the *scoring* consequence is established; "impose floors" is the natural operationalization rather than a benchmarked method.

## What the agent does
Sets **conservative floors per `(cell_type, batch)`** where the annotation is trustworthy and support exists, protects coherent rare neighbourhoods identified from train-only expression, and achieves balance by **downsampling common groups around them** rather than by duplicating rare cells — duplicates alter neighbour density and make uncertainty look smaller than it is. Read the per-label isolated scores, not only their means. The `cell_type` label may be read on training rows to protect rare types, but a label-derived quantity must never enter `var['curation_selected']`.

## The biology, explained
Rare populations are the first casualties of every other lever: batch balancing removes them proportionally, QC removes them because they are often small and shallow, geometric sketching can miss them, and doublet detectors flag them because they are unusual. They are also frequently the only biology present in one tissue or protocol, which makes them simultaneously the most fragile and the most confounded part of the design. Deleting them *improves* apparent mixing, because the hard neighbourhoods simply vanish.

## Why it improves the training data / prediction
Directly scored: `isolated_label_f1` and `isolated_label_asw` are two of the six `bio_score` components. Because a high overall biology score can conceal rare-state failure — common labels dominate `ari`, `nmi` and `label_asw` — track the isolated-label metrics *separately* after every filter, and read `isolated_label_f1_per_label` / `isolated_label_asw_per_label` in the runner JSON rather than only their means. **Evidence strength:** the rare-population behaviour of integration methods is a dedicated component of the scIB analysis, so the *scoring* consequence is established; "impose floors" is the natural operationalization rather than a benchmarked method.

## Use when
- Isolated-label metrics are weak or another lever disproportionately removes rare groups.

## Do not use when / cautions
- **Revert if** mislabeled outliers are protected solely because they are rare.
- Preserving only named labels misses continuous rare states; oversampling duplicates changes geometry and creates false confidence. The action space forbids duplication anyway — preserve rare cells only by downsampling the common groups around them.
- The `min_cells_per_cell_type` floor is a validator minimum, not a target. Retaining exactly 5 training cells of a type is legal and nearly useless: the label is still scored on the full, fixed evaluation cohort, and five reference cells give ComBat, Harmony and the neural encoders almost nothing from which to estimate the map in that region.

## Applies to (per dataset)
- **pancreas** — `t_cell` 5 train cells (**all five must be retained**; the floor resolves to `min(5, 5)`), `schwann` 17, `epsilon` 24, `mast` 30, `macrophage` 55. Five labels are below 60 training cells.
- **lung** — `Ionocytes` 32 train cells across `A1`-`A6`, `Type 1` 296 across `B1`-`B4` only, `Lymphatic` 239, `Neutrophils_IL1R2` 330. `Ionocytes` is the smallest label in the package relative to its dataset.
- **immune** — `Plasma cells` 89 train cells, `CD10+ B cells` 145, `Megakaryocyte progenitors` 190, `Monocyte progenitors` 302, `Erythroid progenitors` 325. Note the smallest non-empty `(batch, cell_type)` training cell here is 4 cells — the validator floors are *marginals*, so satisfying them does not protect a specific cross-cell.
- **All three** — the `min_cells_per_cell_type` floor is a validator minimum, not a target. Retaining exactly 5 training cells of a type is legal and nearly useless: the label is still scored on the full, fixed evaluation cohort, and five reference cells give ComBat, Harmony and the neural encoders almost nothing from which to estimate the map in that region. (The isolated-label F1's `k` shrinks to `min(15, label_size - 1)` using the label's size **in the evaluation cohort**, which curation cannot change in either direction — so a thinly-curated label is punished through the embedding, not through `k`.)

## Procedure
1. On the training cells only, read train counts per `(cell_type, batch)`, label batch entropy, local density, and marker coherence; read the per-label isolated scores, not only their means.
2. Impose conservative floors for rare groups (at or above the validator floor, with real margin) and protect coherent rare neighbourhoods.
3. Achieve balance by downsampling common groups around the rare ones; never duplicate rare cells.
4. Re-check retention of every rare `(cell_type, batch)` cross after **every** proposed filter, not only the label marginals.

## Validation checks
- **Keep if** isolated-label F1/ASW and biology score improve without sacrificing batch mixing broadly.
- **Revert if** mislabeled outliers are protected solely because they are rare.

## Failure modes
- Preserving only named labels misses continuous rare states; oversampling duplicates changes geometry and creates false confidence.

## Evidence / sources
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (isolated-label evaluation; rare-population behaviour across methods).
- Hie et al., *Cell Systems* 8:483-493, 2019, https://doi.org/10.1016/j.cels.2019.05.003 (coverage-based selection as the alternative to frequency-preserving sampling).
