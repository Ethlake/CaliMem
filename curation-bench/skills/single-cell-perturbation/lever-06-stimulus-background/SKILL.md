# Lever 6 — Stimulus / treatment-background selection
## One-line decision
Use this lever when a held-out target requires a perturbation×background interaction that only surfaces under some applied stimulus (cytokine, drug, immune co-culture). Treat lightly / avoid when the dataset has no applied environmental treatment axis (resting cells only).

## Lever metadata
- **Group**: B — Covariate-axis composition
- **Strength**: Core
- **Acts on**: `obs` condition / treatment field (Jiang24 cytokines, Frangieh21 immune conditions, McFaline23 drugs)
- **Evidence quality**: demonstrated-for-perturbation-prediction (benchmarked transfer axis + biologically demonstrated effect-modifier)

## What the agent does
Choose which *applied environmental conditions* — the experimentally imposed background a perturbation is measured against — to include in TRAIN. This axis is *orthogonal* to cell line (lever 5) and to dose (lever 7). Concretely:
- include/exclude specific cytokine stimuli, drug backgrounds, or immune co-culture conditions;
- decide whether to train on `(perturbation × condition A, B)` to predict `(perturbation × condition C)`.

Because the eval is a covariate-transfer split (train on some backgrounds → predict a held-out background), the conditions you include *define* the interaction the model can learn.

## The biology, explained
- *Stimulus / treatment background*: a soluble or cellular signal applied to *all* cells in a well, on top of the genetic perturbation. It shifts the baseline state and can rewire which genes a perturbation affects.
- *Cytokine*: a small secreted signaling protein cells use to communicate; *IFN-γ* and *TNF-α* drive inflammatory/antiviral programs, *TGF-β* drives growth-arrest/fibrotic programs, *IFN-β* an antiviral program. Adding a cytokine puts cells in an "alarmed"/activated state, so a knockout's effect is read against that activated background.
- *Immune co-culture*: growing target cells together with immune cells — here *TILs* (tumor-infiltrating lymphocytes) — so cancer cells experience real immune attack rather than a single purified signal.
- *MOI* (multiplicity of infection): the average number of perturbation-carrying viral constructs per cell; high MOI means more than one perturbation per cell.
- *Orthogonality*: this background axis sits *on top of* the genetic perturbation and is independent of which cell line (lever 5) and which dose (lever 7) — three separable covariate axes that the eval can hold out individually.

## Why it improves the training data / prediction
The treatment background is a genuine **effect-modifier**: the *same* gene knockdown can be silent in a resting cell and strongly phenotypic in a cytokine-activated one. This is Frangieh's signature result — IFN-γ/JAK-STAT and antigen-presentation dependencies, and CD58 loss, surface *only* under immune pressure.

Consequences for the training data:
- Including the right backgrounds means TRAIN actually contains the interaction the eval asks about.
- Excluding a background the target requires forces blind extrapolation.

PerturBench formalizes this as a covariate-transfer task, using Frangieh21's three biological states and Jiang24's cytokine conditions *explicitly* as the held-out covariate — i.e. condition composition is part of the prediction task definition, not an afterthought.

*Evidence strength: demonstrated as a benchmarked transfer axis (PerturBench), and biologically demonstrated as a real effect-modifier (Frangieh, Jiang).* The mechanistic claim "the background changes the response" is strongly supported; the optimization claim "which backgrounds to include maximizes transfer" remains a tuning heuristic.

## Use when
- The held-out target needs an interaction present only under some stimulus/background.
- The dataset has an applied-condition axis (Frangieh21 immune conditions, Jiang24 cytokines, McFaline23 drugs).
- You can map which background(s) the eval query requires and include exactly those in TRAIN.
## Do not use when / cautions
- The dataset has no applied environmental treatment axis (Norman19, resting K562).
- Do not move the held-out condition's cells into TRAIN; that leaks the transfer target.
- Do not confuse this axis with dose (lever 7) or cell line (lever 5) — keep them orthogonal.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: no — no applied environmental treatment axis (CRISPRa in resting K562).
- **Frangieh21 (Cas9 KO · covariate_transfer)**: yes — 3 immune conditions (control, IFN-γ, TIL co-culture) are the primary covariate-transfer axis (`obs` condition field; per-cell `MOI`/`sgRNA`/`UMI_count`). The canonical treatment-background dataset.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: partial — 5 drug backgrounds × 3 doses can be read as treatment backgrounds for the CRISPRi KOs (`obs` drug/dose fields).
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: yes — 5 cytokine treatments (IFN-β, IFN-γ, TNF-α, TGF-β1, insulin) crossed with 6 lines (treatment/condition `obs` field; `guide` + `mixscale_score`).

## Procedure
1. On the TRAIN split only, read the condition/treatment `obs` field; enumerate available backgrounds.
2. Identify which background(s) the held-out eval query requires (the interaction it tests).
3. Include those required backgrounds in TRAIN; never include the held-out target condition's cells.
4. Keep the same perturbation set measured across the included backgrounds so the interaction is observable.
5. Optionally retain extra related backgrounds only if they sharpen, not blur, the target interaction.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- Confirm the target interaction is actually present in TRAIN (the relevant background × perturbation cells exist).
- Check that the held-out condition is fully absent from TRAIN (no leakage of the transfer covariate).

## Failure modes
- Omitting a background the target requires forces blind extrapolation and collapses transfer accuracy.
- Treating a background as inert when it is a real effect-modifier mislabels silent/phenotypic responses.
- "Which backgrounds maximize transfer" is a tuning heuristic, not a proven rule.

## Evidence / sources
- Wu, Wershof, Schmon et al. 2024, *PerturBench: Benchmarking Machine Learning Models for Cellular Perturbation Analysis*, arXiv:2408.10609. https://arxiv.org/abs/2408.10609 — defines covariate transfer; uses Frangieh21 states and Jiang24 cytokine conditions as held-out covariates.
- Frangieh, Hsu, Melms et al. 2021, *Multimodal pooled Perturb-CITE-seq screens in patient models define mechanisms of cancer immune evasion*, Nature Genetics 53:332–341. https://doi.org/10.1038/s41588-021-00779-1 — three immune conditions; condition-dependent dependencies (IFN-γ/JAK-STAT, CD58).
- Jiang, Dalgarno, Papalexi et al. 2025, *Systematic reconstruction of molecular pathway signatures using scalable single-cell perturbation screens*, Nature Cell Biology 27:505–517. https://doi.org/10.1038/s41556-025-01622-z — 1,500+ perturbations across 6 lines × 5 signaling contexts.
