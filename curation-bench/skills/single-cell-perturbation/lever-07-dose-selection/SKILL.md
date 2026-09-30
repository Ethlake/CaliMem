# Lever 7 — Dose selection
## One-line decision
Use this lever (a designed dose grid) **only for McFaline23**: decide which dose levels carry real, separable signal versus which are sub-threshold and should be dropped or pooled. Treat lightly / avoid when there is no dose axis — for Norman19 and Frangieh21 dose is absent/constant, and Jiang24 has only a *realized*-dose analog (`mixscale_score`), not a designed grid.

## Lever metadata
- **Group**: B — Covariate-axis composition
- **Strength**: Core
- **Acts on**: `obs` dose field (McFaline23 `dose` ∈ {0, 1, 10}); realized-dose analog `mixscale_score` in Jiang24
- **Evidence quality**: mixed/cautionary (dose-as-real-signal demonstrated; "drop sub-threshold doses" is well-motivated QC, not head-to-head benchmarked in these four datasets)

## What the agent does
Decide which *dose levels* of the applied treatment carry real, separable signal versus which are sub-threshold. Concretely:
- **Keep** doses whose treated cells are separable from control as distinct TRAIN conditions.
- **Drop or pool** doses below the effective threshold (indistinguishable from control).
- Equivalently, choose whether to treat dose as a modeled (continuous) covariate at all, or collapse across doses.

(These four datasets have a dose axis but *no timepoint axis*, so dose is the only intra-condition intensity covariate.) Dose is an `obs` field where present (McFaline23). For genetic screens the analog is filtering/weighting cells by realized knockdown strength (`mixscale_score`, Jiang24).

## The biology, explained
- *Dose*: the concentration/amount of the applied treatment (or, by extension, the strength of the knockdown). *Dose-response* is the monotone-ish relationship between dose and the magnitude of the transcriptional shift.
- *sci-Plex*: the multiplexed chemical-screen method (Srivatsan 2020) that tagged each well's cells with a "nuclear hash" barcode so thousands of (drug × dose) conditions could be pooled and sequenced; it established that single-cell transcriptomes resolve graded dose-response.
- *Effective dose / threshold*: below some concentration a drug produces no transcriptional change, so those cells are effectively unperturbed controls mislabeled as "treated."
- *mixscale_score* (Jiang24): a per-cell continuous estimate of how strongly a CRISPRi knockdown actually took effect — a data-driven analog of "realized dose" for genetic perturbation, letting you weight or filter cells by effect strength.
- *Designed grid vs realized dose*: McFaline23 has a *designed* drug dose grid (an experimentalist set 0/1/10); Jiang24 has only *realized* dose inferred post-hoc from the data via `mixscale_score`. These are handled differently (drop/pool a designed level vs filter/weight cells).

## Why it improves the training data / prediction
Pooling all doses dilutes signal two ways:
- **Label noise**: sub-threshold doses inject control-like cells under a "perturbed" label.
- **Gradient blur**: averaging across a true dose-response collapses a structured gradient into a single blurred mean, discarding information the model could use.

Keeping doses that carry signal, or modeling dose explicitly, lets the model learn the response *curve* rather than a point estimate. CPA treats dose as a continuous covariate and predicts dose-response curves, including for unseen dosages, precisely because dose is a real generative factor. For genetic screens the analog is filtering/weighting by realized knockdown strength (mixscale), which sharpens the perturbation signal.

*Evidence strength: dose-as-real-signal is demonstrated (sci-Plex dose-response; CPA dose extrapolation); "drop sub-threshold doses improves prediction" is well-motivated QC rather than a head-to-head benchmarked result in these four datasets.* For genetic Perturb-seq specifically, weighting by knockdown strength is demonstrated to improve effect estimation (Jiang/Mixscale) — the closest dose-analog.

## Use when
- (McFaline23) a designed multi-dose drug grid exists and some doses are plausibly sub-threshold.
- You want to model dose as a continuous covariate / learn a dose-response curve.
- (Jiang24) you want to filter or weight cells by realized knockdown strength via `mixscale_score`.
## Do not use when / cautions
- There is no dose axis (Norman19, Frangieh21) — do not invent one; guide `coverage`/`UMI_count` are read-depth, not dose.
- You would drop a dose that actually carries signal — verify it is control-like first.
- Do not conflate read-depth or guide coverage with biological dose.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: no dose axis (CRISPRa single intended level); guide `coverage`/`UMI_count` are read-depth, not dose.
- **Frangieh21 (Cas9 KO · covariate_transfer)**: no designed dose axis (single condition strengths); knockdown-strength filtering possible but no dose field.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: yes — 3 explicit drug dose levels (dose `obs` field); the only one of the four with a designed multi-dose drug grid.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: yes, as *realized* dose via `mixscale_score` (continuous knockdown-strength filtering/weighting), not a designed dose grid.

## Procedure
1. On the TRAIN split only, read the `dose` `obs` field (McFaline23: {0, 1, 10}).
2. For each dose, compare its treated cells to control: is the transcriptional shift separable from control?
3. Drop or pool doses that are control-like (sub-threshold), or retain dose as a modeled continuous covariate.
4. (Jiang24) instead read `mixscale_score`; filter/down-weight low-knockdown cells to sharpen perturbation signal.
5. Keep the doses/cells that carry signal as distinct TRAIN conditions.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- Verify a dropped dose is genuinely control-like (no separable shift) before removing it.
- After filtering by `mixscale_score`, confirm the retained cells show a sharper perturbation signature.

## Failure modes
- Pooling sub-threshold doses injects control-like label noise; averaging a true gradient blurs the response.
- Dropping a dose that carries signal discards real generative structure.
- "Drop sub-threshold doses improves prediction" is well-motivated QC, not benchmarked head-to-head here — treat as a careful default, not a guarantee.

## Evidence / sources
- Srivatsan, McFaline-Figueroa, Ramani et al. 2020, *Massively multiplex chemical transcriptomics at single-cell resolution*, Science 367:45–51 (sci-Plex). https://doi.org/10.1126/science.aax6234 — 188 compounds × 4 doses; single-cell dose-response.
- Lotfollahi, Klimovskaia Susmelj, De Donno et al. 2023, *Predicting cellular responses to complex perturbations in high-throughput screens*, Molecular Systems Biology 19:e11517 (CPA). https://doi.org/10.15252/msb.202211517 — dose as continuous covariate; dose-response-curve and unseen-dose prediction.
- Jiang, Dalgarno, Papalexi et al. 2025, Nature Cell Biology 27:505–517. https://doi.org/10.1038/s41556-025-01622-z — Mixscale per-cell knockdown-strength weighting (realized-dose analog for genetic screens).
