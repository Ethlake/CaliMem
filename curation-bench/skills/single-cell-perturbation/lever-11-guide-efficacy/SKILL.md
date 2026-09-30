# Lever 11 — Guide-level efficacy / per-guide aggregation
## One-line decision
Use this lever when a gene is hit by multiple sgRNAs and dead/inefficient guides (or escaping cells) would dilute the gene-level pseudobulk toward zero. Treat lightly / avoid when only one guide per gene exists or per-cell efficacy cannot be assessed at all.

## Lever metadata
- **Group**: C — Perturbation & guide selection
- **Strength**: Established
- **Acts on**: `guide_id` / `sgRNA` / `guide_identity` / `gRNA_id`, `mixscale_score` (Jiang24), per-cell expression vs control neighbours
- **Evidence quality**: mixed/cautionary — guide heterogeneity and escaping cells are robustly demonstrated and cleaning *demonstrably* sharpens DE; the prediction-benchmark delta specifically is well-motivated but more often validated as DE/signal-quality improvement

## What the agent does
For each gene hit by **multiple sgRNAs (3–6/gene)**, decide which guides to keep before collapsing to a gene label. (a) Classify each guide's cells as genuinely *perturbed* vs *escaping* (control-like) and **drop dead/inefficient guides** whose cells are control-like; and/or (b) **aggregate per-guide first, then per-gene** (compute the effect per effective guide, then combine) rather than pooling all guide-cells of a gene into one bag — so a high-count weak guide does not dominate a low-count strong one.

## The biology, explained
Two cells both carrying "a guide for gene X" can differ enormously: one guide may strongly repress X, another may barely touch it (poor on-target efficiency), and even within an effective guide a fraction of cells **escape** the intended knockdown. **Mixscape** (Papalexi et al.) builds a per-cell "perturbation signature" (cell expression minus the mean of its nearest control neighbours) and fits a two-component mixture to separate truly *perturbed* from *escaping* cells. Escaper rates are substantial: only ~70–80% of sgRNAs give true loss-of-function (so ~20–30% of detected-sgRNA cells are control-like escapers, per MUSIC), and low-efficiency-cell filtering removes an *average of ~41% of cells* in MUSIC (vs ~6% for standard cell QC), dropping a whole perturbation when >90% of cells are escaper-like. (The often-quoted ~75%-escape figure is for specific extreme mixscape screens, not the typical rate.) Jiang24's `mixscale_score` is a continuous version of this per-cell strength estimate. Direct-capture Perturb-seq (Replogle et al.) showed multiple active sgRNAs improve efficacy and that guides differ in potency.

## Why it improves the training data / prediction
If dead guides are pooled into the gene's pseudobulk, the gene-level delta is **attenuated toward zero** (diluted by control-like escapers), so the model learns a systematically muted, biased target — and the dilution is uneven across genes, distorting the relative geometry the model fits. Filtering escapers / dead guides yields a cleaner, higher-contrast gene-level signal; per-guide-then-per-gene aggregation prevents a single high-count weak guide from swamping a low-count strong one. **Honest evidence strength:** guide-efficacy heterogeneity and escaping cells are *robustly demonstrated* (mixscape, direct-capture Perturb-seq), and removing escapers *demonstrably* sharpens DE in the source papers; that this specific cleaning *raises a held-out perturbation-prediction score* is well-motivated and consistent with practice but is more often validated as a DE/signal-quality improvement than a prediction-benchmark delta — so it is prediction-relevant QC with strong mechanistic backing.

## Use when
- A gene has 3–6 sgRNAs and you can estimate per-guide or per-cell efficacy.
- A per-cell strength score exists (`mixscale_score`) or mixscape-style control-neighbour signatures are computable.
- You suspect gene-level effects are attenuated by escapers (KO/CRISPRi screens).

## Do not use when / cautions
- Only one guide per gene/construct and no per-cell efficacy signal — nothing to select on.
- You would threshold escapers using a score leaked from test cells — TRAIN only.
- Filtering so hard that >90%-escaper perturbations vanish silently — record those drops; they interact with coverage (lever 12).


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: `guide_identity` is per-construct; CRISPRa singles/combos — keep effective guides per gene/combo and **aggregate per guide-pair for combos**.
- **Frangieh21 (Cas9 KO · covariate_transfer)**: `sgRNA` identity plus `MOI`/`UMI_count`; mixscape-style escaping-cell classification per sgRNA is applicable.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: `gRNA_id`/`guide_number` give guide identity but no native mito/mixscape score, so efficacy must be inferred (e.g. per-guide E-distance vs control) before per-gene collapse.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: best supported — `mixscale_score` is provided per cell, so threshold escaping cells directly and weight per `guide` before per-TF aggregation.

## Procedure
1. On the **TRAIN split only**, list guides per gene (`guide_id`/`sgRNA`/`gRNA_id`/`guide_identity`).
2. Estimate per-cell efficacy: read `mixscale_score` (Jiang24) or build a mixscape signature (cell − mean nearest control neighbours) and fit the two-component mixture.
3. Drop escaping (control-like) cells; drop guides whose cells are overwhelmingly escaper-like (e.g. >90%).
4. Compute the effect per surviving guide, then aggregate per-guide → per-gene (don't pool raw cells), so weak high-count guides don't dominate.
5. For Norman19 combos, aggregate per guide-pair before forming the combo label.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- Confirm filtered gene-level |logFC| / E-distance *increases* vs the naive all-cells-pooled version (sharper signal).
- Sanity-check escaper fraction per guide against expectation (~20–30% typical; flag extremes near ~90%+).

## Failure modes
- Inferring efficacy from a weak proxy (McFaline23) can misclassify; per-guide E-distance is noisier than a native score.
- Dropping escapers can also drop real low-MOI signal if the mixture is poorly fit — check cell counts (lever 10) first.
- Per-gene collapse without per-guide aggregation lets one dominant weak guide bias the target.

## Evidence / sources
- Replogle, Bonnar, Pogson, et al. (2020), *Combinatorial single-cell CRISPR screens by direct guide RNA capture*, Nature Biotechnology 38:954-961. https://doi.org/10.1038/s41587-020-0470-y (multiple active sgRNAs; per-guide potency).
- Papalexi, Mimitou, Butler, et al. (2021), Nature Genetics 53:322-331 — **mixscape**, detecting/removing escaping cells. https://doi.org/10.1038/s41588-021-00778-2
- Gasperini, Hill, McFaline-Figueroa, et al. (2019), Cell 176(1-2):377-390 — at-scale CRISPRi with per-guide effect heterogeneity. https://doi.org/10.1016/j.cell.2018.11.029
- Tsherniak, Vazquez, Montgomery, et al. (2017), Cell 170(3):564-576 — DepMap genome-scale per-guide efficacy metrics. https://doi.org/10.1016/j.cell.2017.06.010
- Duan, Zhang, Wang, et al. (2019), *MUSIC*, Nature Communications 10:2233 — ~70–80% of sgRNAs give true LOF; low-efficiency filtering removes ~41% of cells on average. https://doi.org/10.1038/s41467-019-10216-x
