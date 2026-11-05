# Lever B5 — Training-source / study composition
## One-line decision
Use this lever when one training source is an outlier in depth, complexity, or class composition relative to the others, or contributes cells for only a subset of classes — decide which training sources enter the artifact as whole units or as downsampled units, drop a thin idiosyncratic source, but never touch the fixed evaluation domains and never strip a class of its only supporting source (§B8).

## Lever metadata
- **Group**: B — Domain / source composition
- **Strength**: Core
- **Acts on**: `obs['study']`, `obs['batch']` restricted to `split == 'train'`; per-source `obs['ncounts']` (library size — the sum of a cell's values) and `obs['ngenes']` (complexity — the count of non-zero genes); `uns['schema']` — `split_source` on all three files, `technology_split_map` and `underlying_studies` only on `pancreas_crosstech`, `protocol_split_map` only on `pbmc_crossprotocol`
- **Evidence quality**: Core — the underlying phenomenon (batch effects confound single-cell analysis; cross-study transfer is the harder regime) is strongly established; the specific "drop batch *i*, keep batch *j*" selection rule is a heuristic that must be measured on validation, one factor at a time

## What the agent does
Chooses which training **sources** — studies, and within a study which sub-batches — to keep, drop, or reweight, and in what proportion. Concretely: subset `obs['study']` / `obs['batch']` within the training split; equalize contributions across sub-batches; or drop a sub-batch that is an outlier on depth, complexity, or class composition. Decide which training sources enter the artifact, as whole units or as downsampled units. Where a source is thin and idiosyncratic — `inDrop4` supplies just 2 `acinar`, 1 `mast` and 1 `epsilon` cell on `pancreas_crosstech` — dropping it is a legitimate hypothesis. Where a source is the *only* support for a class, §B8 protects it and it must stay. The evaluation domains are fixed and must never be touched.

## The biology, explained
A **study** is one lab's experiment on its own donors, with its own tissue handling, dissociation enzyme, and analysis pipeline. A **batch** is a group of cells processed together (one 10x channel, one plate, one capture run). Both introduce systematic, non-biological shifts in expression: dissociation stress programs, differential capture of fragile cell types, and reagent-lot effects are all real and all confounded with the biological signal. In this package the batch structure is deliberately *nested inside* the transfer design — on `pancreas_crosstech` the four training batches `inDrop1`–`inDrop4` are four separate inDrop runs from the Baron study, with measurably different depth (median `ncounts` 4,647–5,958) and different class composition.

## Why it improves the training data / prediction
A reference whose classes are entangled with its sub-batches teaches the classifier a batch-specific decision rule. If `epsilon` cells appear almost entirely in `inDrop3`, the model's `epsilon` boundary encodes `inDrop3`'s technical signature as well as epsilon biology, and that signature does not exist in the CEL-Seq test domain. Balancing sub-batch contributions within each class removes the aliasing; dropping an outlier batch removes a source of within-reference heterogeneity that the model must otherwise spend capacity explaining. The counterweight is that **within-reference diversity is also the only proxy you have for the shift you will face**: a reference built from a single homogeneous batch is a sharper but more brittle fit, and Abdelaal's cross-dataset experiments show that transfer performance drops precisely when the reference is narrower than the query. **Evidence strength: the underlying phenomenon is strongly established; the specific selection rule is a heuristic.** That batch effects confound single-cell analysis and that cross-study transfer is the harder regime is demonstrated across the field (Luecken & Theis 2019; Luecken et al. 2022; Abdelaal et al. 2019). That "drop batch *i*, keep batch *j*" raises macro F1 on a given held-out technology is not predictable in advance and must be measured on validation, one factor at a time.

## Use when
- One training source is an outlier in depth, complexity, or class composition relative to the others, or contributes cells for only a subset of classes.

## Do not use when / cautions
- **Inert on `pbmc_open_set`** — one study, one protocol, so `study` and `batch` are constant across training rows and there is no unit to drop.
- **Collapses into §B6 on `pbmc_crossprotocol`** — two protocols, where dropping one halves the data and removes the only chemistry diversity the model has.
- It bites almost entirely on `pancreas_crosstech`'s four inDrop batches (1,930 / 1,716 / 3,602 / 1,301 cells) — and there all four are the *same* study and *same* chemistry, so pruning buys within-technology homogeneity while doing nothing about the cross-technology shift the benchmark scores.
- Within-reference diversity is also your only proxy for the shift you will face; a narrower reference is a sharper but more brittle fit.
- **Revert if:** the training set collapses toward a single source, or a class's support falls below its floor, or the gain is confined to one evaluation group.


## Applies to (per dataset)
- **`pancreas_crosstech`** — the primary instance, and the only one with real internal structure. Training is Baron only, subdivided into `obs['batch'] ∈ {inDrop1, inDrop2, inDrop3, inDrop4}` (≈1,301–3,602 cells each); `obs['study']` is constant at `Baron` within training, and `obs['protocol']` is constant at `inDrop`. Cross-tabulate `cell_type × batch` before doing anything: the rare classes (`epsilon`, `mast`, `macrophage`, `quiescent_stellate`) are the ones at risk of batch aliasing, and they are also the ones macro F1 weights most heavily.
- **`pbmc_crossprotocol`** — `obs['study']` is a single constant value; the training structure is two protocols (`10x Chromium v2`, `10x Chromium v3`), so this lever collapses into §B6.
- **`pbmc_open_set`** — single study, single protocol, `group_split_rule = "within_group"`; there is no source axis to compose. The lever is inert here, and its inertness is worth stating in the log so that a null result on this dataset is not mistaken for a failed composition choice.

## Procedure
1. Decide which training sources enter the artifact, as whole units or as downsampled units, subset via `obs['study']` / `obs['batch']` on `split == 'train'`.
2. Cross-tabulate `cell_type × batch` (or `× protocol`) first; equalize contributions across sub-batches, or drop a sub-batch that is an outlier on depth, complexity, or class composition.
3. Where a source is thin and idiosyncratic (e.g. `inDrop4`'s 2 `acinar`, 1 `mast`, 1 `epsilon` on `pancreas_crosstech`), dropping it is a legitimate hypothesis.
4. Where a source is the *only* support for a class, keep it — §B8 protects it. Never touch the fixed evaluation domains.

## Validation checks
- **Keep if:** `by_group` macro F1 improves on the *evaluation* domains, not just overall, and no class loses its only supporting source.
- **Revert if:** the training set collapses toward a single source, or a class's support falls below its floor, or the gain is confined to one evaluation group.

## Failure modes
- Inert on `pbmc_open_set` (one study, one protocol, so `study` and `batch` are constant across training rows and there is no unit to drop), and collapsing into §B6 on `pbmc_crossprotocol` (two protocols, where dropping one halves the data and removes the only chemistry diversity the model has). It bites almost entirely on `pancreas_crosstech`'s four inDrop batches (1,930 / 1,716 / 3,602 / 1,301 cells) — and there all four are the *same* study and *same* chemistry, so pruning buys within-technology homogeneity while doing nothing about the cross-technology shift the benchmark scores. Within-reference diversity is also your only proxy for the shift you will face; a narrower reference is a sharper but more brittle fit.

## Evidence / sources
- Luecken MD & Theis FJ 2019, *Current best practices in single-cell RNA-seq analysis: a tutorial*, **Molecular Systems Biology** 15:e8746. https://doi.org/10.15252/msb.20188746
- Luecken MD, Büttner M, Chaichoompu K, et al. 2022, *Benchmarking atlas-level data integration in single-cell genomics*, **Nature Methods** 19:41–50. https://doi.org/10.1038/s41592-021-01336-8
- Abdelaal T, et al. 2019, **Genome Biology** 20:194. https://doi.org/10.1186/s13059-019-1795-z (inter-dataset transfer as the revealing test).
