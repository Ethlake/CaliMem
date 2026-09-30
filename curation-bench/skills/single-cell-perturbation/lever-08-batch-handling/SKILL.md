# Lever 8 — Batch / replicate handling
## One-line decision
Use this lever whenever a batch/replicate `obs` field exists: include/integrate batches deliberately, split replicate-aware, and correct for batch before any PCA/distance-based vetting. Treat lightly / avoid blind, aggressive integration — over-correction can remove genuine perturbation signal; prefer retaining batch as a modeled covariate.

## Lever metadata
- **Group**: B — Covariate-axis composition
- **Strength**: Core
- **Acts on**: `obs` batch/replicate field (`PCR_plate` / `Batch_info` / `gemgroup`); also depth fields (`UMI_count`, `coverage`)
- **Evidence quality**: DE/QC-best-practice (strongly demonstrated for valid DE / effect estimation; effect on prediction accuracy is an inherited clean-target principle, not benchmarked head-to-head here)

## What the agent does
Three coupled decisions:
- (i) **Which batches/replicates to include or exclude** — e.g. drop a batch that is an outlier or confounded with a condition.
- (ii) **Modeling unit** — whether to use the *replicate* (or pseudobulk-per-replicate) rather than the individual cell.
- (iii) **Integrate vs retain** — whether to *integrate* (batch-correct) across batches before training, or retain batch as a modeled covariate.

Batch/replicate is an `obs` field where present (`PCR_plate` / `Batch_info` / `gemgroup`). Crucially: correct for batch *before* any PCA/distance-based vetting, since unhandled batch confounds the response.

## The biology, explained
- *Batch / batch effect*: systematic, non-biological variation from when/where/how cells were processed (capture day, lane, reagent lot). It shifts expression in ways unrelated to the perturbation and can *correlate with* the condition of interest, confounding the response.
- *Replicate*: an independent repeat of a condition (separate well/capture). *Biological replicate* = independent biological sample; *technical replicate* = re-measurement of the same sample. Key statistical point: cells from one replicate are *not* independent samples of the perturbation effect — they share that replicate's batch state.
- *Pseudobulk*: summing/averaging counts of all cells in one (replicate × condition) group into a single bulk-like profile, so the unit of analysis is the replicate, not the cell — respecting the true number of independent samples.
- *gemgroup* (Norman19) / *Batch_info* (Jiang24): per-cell batch identifiers (a "GEM group" is one droplet-capture batch in 10x Genomics chemistry).
- *Why batch ≠ replicate handling alone*: even with replicates, batch can *correlate with* the condition of interest (e.g. a condition run on its own plate), which is what makes blind splitting leak and makes a confounded batch dangerous.

## Why it improves the training data / prediction
Treating individual cells as independent replicates dramatically inflates effective sample size and produces false perturbation signal that is really batch structure — Squair et al. showed this drives large false-discovery rates in single-cell DE, and that replicate-aware pseudobulk aggregation abolishes those false discoveries.

For a predictor the consequences are:
- (a) train/test splits that don't respect batch can **leak batch identity** and inflate apparent accuracy;
- (b) batch confounded with condition lets the model "predict" the condition from the **batch artifact** instead of the biology;
- (c) per-replicate **pseudobulk** gives cleaner, less zero-inflated targets.

The single-cell best-practices review codifies replicate-aware design and batch integration as standard, while cautioning that over-aggressive integration can remove genuine perturbation signal.

*Evidence strength: strongly demonstrated for valid DE / effect estimation (Squair 2021) and codified as best practice (Heumos 2023); its effect specifically on perturbation-prediction accuracy is an inherited principle (clean, leak-free targets) rather than a head-to-head benchmark in these four datasets.* Practical recommendation: replicate-aware splitting and pseudobulk targets, with batch retained as a covariate rather than blindly integrated away.

## Use when
- A batch/replicate `obs` field exists (Norman19 `gemgroup`, Jiang24 `Batch_info`).
- You are about to run PCA / distance-based vetting — correct/account for batch first.
- A batch is an outlier or confounded with a condition (drop or model it explicitly).
- You want cleaner, less zero-inflated targets via per-replicate pseudobulk.
## Do not use when / cautions
- Avoid blind, aggressive integration that erases real perturbation signal — prefer batch as a modeled covariate.
- Do not treat individual cells as independent replicates of the effect (inflates sample size, fabricates signal).
- Do not split such that the same batch spans train and target (leaks batch identity).


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: yes — `gemgroup` is the batch/replicate axis (also `UMI_count`, `coverage` for depth).
- **Frangieh21 (Cas9 KO · covariate_transfer)**: partial — replicate/MOI structure present (`MOI`, `UMI_count`), no single clean batch field documented here; handle via per-condition replicate aggregation.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: partial — replicate structure exists via the line × drug × dose design and `gRNA_id`/`guide_number`, but no dedicated batch field noted.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: yes — `Batch_info` is an explicit batch field (and aligns with the line × cytokine design).

## Procedure
1. On the TRAIN split only, read the batch/replicate `obs` field (`gemgroup` / `Batch_info`; else reconstruct from the replicate design).
2. Check whether any batch is confounded with a condition or is a clear outlier; drop or flag it.
3. Define replicate-aware grouping: aggregate to per-(replicate × condition) pseudobulk as the modeling unit where feasible.
4. Correct/account for batch (or carry batch as a modeled covariate) *before* any PCA or distance-based vetting.
5. Ensure the train/target partition does not place the same batch on both sides.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- After batch handling, confirm the perturbation signal survives (integration did not erase it).
- Verify no batch identity leaks across the train/target boundary; check batch is not predictive of the held-out label by itself.

## Failure modes
- Over-aggressive integration removes genuine perturbation signal (Heumos caveat).
- Cells-as-replicates inflates effective N and yields false discoveries (Squair).
- Batch confounded with condition lets the model exploit the artifact instead of the biology.
- Prediction-accuracy benefit is inherited (clean, leak-free targets), not benchmarked head-to-head in these four datasets.

## Evidence / sources
- Squair, Gautier, Kapeller-Libermann et al. 2021, *Confronting false discoveries in single-cell differential expression*, Nature Communications 12:5692. https://doi.org/10.1038/s41467-021-25960-2 — replicate confounding inflates false discoveries; pseudobulk aggregation abolishes them.
- Heumos, Schaar, Lance et al. 2023, *Best practices for single-cell analysis across modalities*, Nature Reviews Genetics 24:550–572 (integration chapter; companion https://www.sc-best-practices.org). https://doi.org/10.1038/s41576-023-00586-w — replicate-aware design and batch integration as standard practice, with over-correction caveat.
