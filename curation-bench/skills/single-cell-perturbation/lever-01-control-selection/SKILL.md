# Lever 1 — Control selection & matching
## One-line decision
Use this lever when the baseline is contaminated (the control mean carries a batch/condition effect the perturbed cells don't share) or controls are noisy/sparse, dragging the Δ (LFC) label. Treat lightly / avoid when controls are already abundant and well-matched, or when aggressive regression-out would strip a perturbation's real cell-cycle/state signal.

## Lever metadata
- **Group**: A — Target construction
- **Strength**: Core
- **Acts on**: `obs` (`is_control` / `perturbation=='control'`, batch field, `cell_line`, condition/treatment, guide-identity columns; non-targeting vs untreated flags); the count/expression matrix used to build the reference vector
- **Evidence quality**: mixed/cautionary (mixscape demonstrated-for-screen-signal; matched-control handling is DE/QC-best-practice; predictor-accuracy gain is plausible-but-not-independently-benchmarked)

## What the agent does
Chooses *which unperturbed cells* define the baseline subtracted to form each perturbation's LFC. Concrete decisions: (a) **pooled vs matched controls** — one global control mean vs a control mean computed *within* the same batch/plate/donor/cell-line as the perturbed cells; (b) **what counts as a control** — non-targeting-guide cells (transduced, guide points at nothing) vs truly untreated cells; (c) **how many control cells** to require before trusting a baseline (drop controls from off-target batches; ensure each `(cell_line, condition)` has enough controls); (d) optional **kNN / mixscape-style local matching** — build each perturbed cell's baseline from control cells in a similar starting state (cell-cycle phase, depth). Optionally **regress out technical-state covariates** (cell-cycle, batch, %mito) before the contrast — but gently. Output of this lever = the reference vector in the LFC. Keep controls present.

## The biology, explained
A CRISPR screen runs in **batches** (cells processed together) on **plates** (well trays), often across **donors** or **cell lines** (e.g. McFaline23's 3 glioblastoma lines; K562 in Norman19). Cells in different batches differ for purely technical reasons (capture efficiency, ambient RNA, depth) — **batch effect**. A **non-targeting guide** control went through the same transduction/selection but targets no gene; it isolates "effect of the perturbed gene" from "effect of being in a CRISPR experiment at all." **Mixscape** (Papalexi 2021) addresses **escaping cells**: in any pooled screen some cells that *received* a guide show no phenotype (failed/incomplete editing), diluting the signal. Mixscape computes a **local perturbation signature** — subtract from every cell the mean of its k≈20 nearest non-targeting neighbours in expression space (removing cell-state and technical variation), then fit a two-Gaussian mixture (perturbed KO vs non-perturbed NP≡NT), classify by posterior >0.5, and drop the NP/escaping cells. This is kNN-matched control subtraction at the single-cell level.

## Why it improves the training data / prediction
The label is a *difference*: if the baseline carries a batch effect the perturbed cells don't (or vice-versa), that artifact is injected straight into the LFC target and the model learns to reproduce it. Batch/plate/donor-matched controls cancel the shared technical component before subtraction. kNN/local-signature matching goes further — removes cell-state confounds (cycle, size) and, via the mixture, removes escaping cells that otherwise attenuate the label toward zero. **Evidence strength (faithful):** Mixscape is *demonstrated* to improve signal-to-noise and recover validated regulators in a real single-cell CRISPR screen (Papalexi 2021, Nat Genet). Matched/replicate-aware control handling is established **best practice for differential expression** (Heumos 2023; Squair 2021) and a direct consequence of the false-discovery analysis in Lever 2. The specific claim that local-signature/kNN matching improves *downstream perturbation-response prediction accuracy* is mechanistically well-motivated but is **better characterized as QC/DE best practice than as a benchmarked predictor-accuracy gain** — treat the prediction benefit as plausible-but-not-independently-benchmarked.

## Use when
- The control mean is contaminated by a batch/condition the perturbed cells don't share.
- Controls are sparse or noisy for some `(cell_line, condition)`, making the baseline untrustworthy.
- A `mixscale_score`/knock-down strength column exists to filter escaping cells (Jiang24).
- Perturbed and control cells differ in starting state (cell-cycle, depth) that kNN matching can equalize.

## Do not use when / cautions
- Controls are already abundant and well-matched within batch/condition — pooled mean is fine; don't over-engineer.
- Regressing out cell-cycle/batch when the perturbation genuinely arrests the cycle — you would erase real signal; apply gently.
- Dropping so many controls that a `(cell_line, condition)` falls below a trustable count.
- Never remove controls entirely — the baseline must remain.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: match within `gemgroup` (the 10x GEM/emulsion batch — the natural batch unit); `guide_identity` assigns single- vs combo-perturbation; `coverage`/`UMI_count` support depth matching. Non-targeting controls are the baseline for every LFC.
- **Frangieh21 (Cas9 KO · covariate_transfer)**: match within the 3 immune conditions (control/IFNγ/co-culture); `MOI`, `sgRNA`, `UMI_count` support guide assignment and depth-aware matching.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: match within cell line × 5 drugs × 3 doses; controls via `gRNA_id`/`guide_number` (non-targeting guides). No mito field, so depth/state matching uses library size only.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: match within `Batch_info` and cell line/cytokine condition; `guide` assigns perturbation; `mixscale_score` (per-cell knock-down strength, the mixscape-family quantity) lets the agent filter escaping cells before forming the baseline — the most directly mixscape-aligned of the four.

## Procedure
1. On the **TRAIN split only**, identify control cells (`is_control` / `perturbation=='control'`; prefer non-targeting over untreated where both exist).
2. Tabulate control counts per batch and per `(cell_line, condition)`; flag groups below the floor.
3. Drop controls from off-target/mismatched batches; for each perturbed group, restrict its baseline to controls sharing its batch/cell-line/condition.
4. (Optional) For each perturbed cell, kNN-match to its k≈20 nearest non-targeting neighbours in expression space (mixscape local signature); where a knock-down score exists, drop escaping cells before averaging.
5. Form the matched control mean = reference vector; compute the LFC against it.
6. A/B vs the pooled-control baseline; keep the choice only if it improves the validation metric.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit paired with rank ≈ 0.5 = mode collapse).
- After matching, control-vs-control LFC across the matched groups should be ≈ 0 (no residual batch signal leaking into the baseline).
- Confirm every retained perturbation still has a baseline meeting the minimum-control floor.

## Failure modes
- Over-zealous covariate regression removes genuine perturbation effects (cycle arrest, stress responses) — label magnitude collapses.
- Over-stratified matching (too many covariates) leaves too few controls per cell, re-inflating baseline variance.
- Treating untreated and non-targeting controls as interchangeable when they differ (transduction effect uncontrolled).
- Mistaking mixscape's escaping-cell removal as a universally benchmarked prediction gain — it is QC-grade evidence here.

## Evidence / sources
- Papalexi, Mimitou, et al. 2021, *Nature Genetics* 53:322–331 — mixscape, local perturbation signature, removing escaping cells. https://doi.org/10.1038/s41588-021-00778-2
- Heumos, Schaar, Lance, et al. 2023, *Nature Reviews Genetics* 24:550–572, "Best practices for single-cell analysis across modalities" (perturbation/DE chapters; https://www.sc-best-practices.org). https://doi.org/10.1038/s41576-023-00586-w
- Squair, Gautier, et al. 2021, *Nature Communications* 12:5692, "Confronting false discoveries in single-cell differential expression" (replicate-aware comparison). https://doi.org/10.1038/s41467-021-25960-2
