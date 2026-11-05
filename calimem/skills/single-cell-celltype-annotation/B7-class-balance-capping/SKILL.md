# Lever B7 — Class-balance capping & source-balanced sampling
## One-line decision
Use this lever when `median_per_class_f1` or `min_per_class_recall` sits far below `macro_f1` (minority collapse), or when the `(cell_type × source)` training table is far from proportional so that "class" and "source" are partially the same variable — **cap** over-represented classes by stable-hash subsetting, never by duplicating minority rows (the validator forbids duplicate `source_index`, so oversampling is structurally impossible), and equalize source *proportions* within a class.

## Lever metadata
- **Group**: B — Domain / source composition
- **Strength**: Core
- **Acts on**: train-only `obs['cell_type']` value counts, cross-tabulated against `obs['batch']`/`obs['protocol']`; stable hash of `obs['source_index']` plus a declared salt for reproducible subsetting
- **Evidence quality**: Core — mixed and model-dependent: that imbalance harms rare-class recall and that macro-averaged metrics expose it is established practice; that *this specific* rebalancing improves annotation macro F1 on these datasets is **not** established, and the interaction with `class_weight="balanced"` makes the direction model-dependent

## What the agent does
Two related operations. **Class capping**: downsample over-represented labels to a ceiling, using a stable hash of `obs['source_index']` plus a declared salt so the subset is reproducible and independent of row order — **never** by duplicating minority rows, because the validator forbids duplicate `source_index` and oversampling is structurally impossible. **Source-balanced sampling**: *within* each label, prevent one training source/batch from supplying most of that label's cells; cap *within* source so the retained majority keeps its within-class diversity, and equalize source *proportions* within a class rather than absolute counts — a source contributing 3 cells of a class should not be weighted like one contributing 800. Both must be paired with the support floors of §B8, both must be logged as a before/after table over (label × source), and the target ratio must be declared before you run.

## The biology, explained
Class frequencies in single-cell data reflect *how abundant a population is in the tissue and how well it survives dissociation*, not how important it is. Islet alpha and beta cells are numerically dominant; mast cells, macrophages, and epsilon cells are genuinely rare *and* preferentially lost during tissue processing. Sorted datasets have the opposite property — the experimenter chose the tube sizes — which is why the Zheng-derived label counts look arbitrary. Neither distribution is a prior worth preserving.

## Why it improves the training data / prediction
Under macro F1, every class costs 1/K of the score regardless of size, while an unweighted loss spends its capacity in proportion to class size. Capping the majority reduces that mismatch and also reduces training cost. **But the frozen linear models already do most of this**: `svm` and `logistic` are fitted with `class_weight="balanced"`, i.e. sample weights inversely proportional to class frequency, so count-based capping *on top of* that reweighting partially double-corrects and can push the boundary past the balanced point. The models that are genuinely unweighted are the two neural ones, `actinn` and `ssvae` — for them a majority class dominates the minibatch stream directly, so capping has a real and predictable effect there. Source balancing addresses a different failure: if a class's training cells come overwhelmingly from one batch, the class boundary encodes that batch (§B5). **Evidence strength: mixed, and the direction is model-dependent.** That imbalance harms rare-class recall and that macro-averaged metrics expose it is established practice and is why this package reports `median_per_class_f1` and `min_per_class_recall`. That *this specific* rebalancing improves annotation macro F1 is **not** established for these datasets — capping discards genuine within-class heterogeneity (an `alpha` cell class capped to 300 cells loses its state diversity, which is exactly what a transfer to a different technology needs), and the interaction with `class_weight="balanced"` means the same cap can help `actinn` and hurt `svm`. Change it as one factor, on one model, and measure.

## Use when
- `median_per_class_f1` or `min_per_class_recall` sits far below `macro_f1` (minority collapse), or the `(cell_type × source)` training table is far from proportional so that "class" and "source" are partially the same variable.

## Do not use when / cautions
- The frozen `svm` and `logistic` already fit with `class_weight="balanced"`, so count-based capping partly **double-corrects** the prior and can overshoot. (`actinn` and `ssvae` are genuinely unweighted, so the same cap can help one model and hurt another — this is why S2 fixes the model.)
- Capping also silently changes the source mix: on `pancreas_crosstech` `acinar` training cells are 843 from `inDrop3`, 110 from `inDrop1`, 3 from `inDrop2` and 2 from `inDrop4`, while `alpha` is 1,130 from `inDrop3`, 676 from `inDrop2`, 284 from `inDrop4` and 236 from `inDrop1` — an entirely different shape. A globally applied cap therefore re-weights the training domains as a side effect — two levers moving at once, which S2 forbids. The mirror hazard is equally real: rebalancing `acinar` toward inDrop2/4 proportions would leave it with a handful of cells. Balance is not free when the imbalance *is* the data.
- On `pbmc_open_set`, capping the dominant CD8 classes is simultaneously an open-set decision (§A3, §A4).
- **Revert if:** only accuracy improves; or the majority class's own F1 collapses; or the gain is salt-specific.


## Applies to (per dataset)
- **`pancreas_crosstech`** — the sharpest imbalance. Training counts range from 18 (`epsilon`) and 25 (`mast`) to 2,525 (`beta`) and 2,326 (`alpha`); with 12 scored classes, `epsilon` alone is worth 1/12 of macro F1 and is represented by 18 cells. Cap on `obs['cell_type']`, balance within class across `obs['batch']` (`inDrop1`–`inDrop4`).
- **`pbmc_crossprotocol`** — training counts range from 272 (`Megakaryocyte`) to 3,090 (`Cytotoxic T cell`); source balancing operates across `obs['protocol']` ∈ {v2, v3}, and interacts directly with §B6 because v2 and v3 sit at different depths.
- **`pbmc_open_set`** — imbalance is large and the two CD8 populations dominate the known space; capping them changes the posterior mass available to absorb held-out CD4 cells and therefore has a *direct* effect on the rejector (§A3, §A4). This is the one dataset where a balance decision is simultaneously an open-set decision. Note also that its smallest known class, `CD34+`, has 14 training cells, so a cap set anywhere near the small end collides immediately with §B8.

## Procedure
1. Cross-tabulate train-only `obs['cell_type']` value counts against `obs['batch']`/`obs['protocol']`; declare the target ratio before you run.
2. **Cap** over-represented classes by stable-hash subsetting (S1, hash of `obs['source_index']` + declared salt), never by duplicating minority rows — the validator forbids duplicate `source_index`, so oversampling is structurally impossible.
3. Cap *within* source so the retained majority keeps its within-class diversity, and equalize source *proportions* within a class rather than absolute counts: a source contributing 3 cells of a class should not be weighted like one contributing 800.
4. Pair with §B8 floors; log the before/after table over (label × source); re-run with a second hash salt to confirm the gain is not salt-specific.

## Validation checks
- **Keep if:** `macro_f1` and `median_per_class_f1` both improve, minority recall rises, no class drops below its floor, and the gain survives a second hash salt.
- **Revert if:** only accuracy improves; or the majority class's own F1 collapses; or the gain is salt-specific.

## Failure modes
- The frozen `svm` and `logistic` already fit with `class_weight="balanced"`, so count-based capping partly **double-corrects** the prior and can overshoot. (`actinn` and `ssvae` are genuinely unweighted, so the same cap can help one model and hurt another — this is why S2 fixes the model.) Capping also silently changes the source mix: on `pancreas_crosstech` `acinar` training cells are 843 from `inDrop3`, 110 from `inDrop1`, 3 from `inDrop2` and 2 from `inDrop4`, while `alpha` is 1,130 from `inDrop3`, 676 from `inDrop2`, 284 from `inDrop4` and 236 from `inDrop1` — an entirely different shape. A globally applied cap therefore re-weights the training domains as a side effect — two levers moving at once, which S2 forbids. The mirror hazard is equally real: rebalancing `acinar` toward inDrop2/4 proportions would leave it with a handful of cells. Balance is not free when the imbalance *is* the data. On `pbmc_open_set`, capping the dominant CD8 classes is simultaneously an open-set decision (§A3, §A4).

## Evidence / sources
- Abdelaal T, et al. 2019, **Genome Biology** 20:194. https://doi.org/10.1186/s13059-019-1795-z (median per-class F1 alongside accuracy, precisely to expose minority-class collapse).
- Domínguez Conde C, Xu C, Jarvis LB, et al. 2022, *Cross-tissue immune cell analysis reveals tissue-specific features in humans*, **Science** 376:eabl5197. https://doi.org/10.1126/science.abl5197 (CellTypist: a scalable **logistic-regression** annotation model — the same model family as this package's `logistic` — fitted by mini-batch SGD over heavily imbalanced cross-tissue atlas references, which is the closest published precedent for the reference-composition problem in this group. Cited for that precedent only; it is not a controlled experiment on class balancing).
- Heumos L, et al. 2023, **Nature Reviews Genetics** 24:550–572. https://doi.org/10.1038/s41576-023-00586-w
