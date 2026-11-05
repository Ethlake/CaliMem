# Lever 3 — Normalization / depth-transform
## One-line decision
Use this lever when you want a different label *geometry* than the default log1p(CP10k) — e.g. to test whether a model-based transform surfaces signal the default flattens. Treat lightly / avoid when CP10k+log1p already validates well: switching the transform *redefines the label* and must earn its keep on its own validation.

## Lever metadata
- **Group**: A — Target construction
- **Strength**: Core
- **Acts on**: `layers['counts']` (raw integer UMIs); recomputes `X`; depth covariates `UMI_count` (Frangieh21, Norman19), `coverage` (Norman19), library size (everywhere)
- **Evidence quality**: general-single-cell (benchmarked for embedding/DE/cell-typing, not a perturbation-prediction-specific ablation; CP10k+log1p is a defensible, well-benchmarked default)

## What the agent does
Chooses how raw integer UMI counts in `layers['counts']` become a continuous, depth-corrected, variance-stabilized value *before* the LFC target is computed. Main options: (a) **library-size CP10k + log1p** — divide each cell's counts by its total, ×10,000 ("counts per 10k"), then log(1+x); the de-facto default; (b) **scran** pooling-based size factors then log; (c) **sctransform / analytic Pearson residuals** — fit a (regularized) negative-binomial with depth as a covariate and use the residuals, skipping the pseudo-count/log heuristic. Recompute `X` from counts with the chosen transform, applied **identically to perturbed and control cells**. The choice fixes the scale on which "fold-change" is even defined — changing it redefines the label, so validate that it helps.

## The biology, explained
Two cells differ in **sequencing depth** (total UMIs) for technical reasons; uncorrected, a deeper cell looks like it expresses every gene more. **Library-size normalization** removes this by rescaling to a common total. The **log1p** transform then **variance-stabilizes**: in count data variance grows with the mean, so highly expressed genes would dominate any distance/loss; the log compresses this and turns multiplicative differences into additive ones — precisely what makes a "log fold-change" meaningful. **Pearson residuals** (Hafemeister & Satija 2019 sctransform; Lause, Berens & Kobak 2021) take a model-based route: assume counts are negative-binomial with mean = gene abundance × cell depth, and report how many SDs each observed count sits from its model expectation — normalizing depth and stabilizing variance in one step. Residuals are good at surfacing genuinely variable genes but yield **no natural fold-change scale** and can **over-amplify low-count genes** if the overdispersion is mis-set.

## Why it improves the training data / prediction
The transform *defines the label's geometry*: a cosine-LFC computed on CP10k+log1p data measures something different from one computed on Pearson residuals, and a transform that fails to stabilize variance lets a handful of high-count genes dominate the cosine and the loss, starving the model of the broadly-distributed perturbation signal. Consistency is mandatory — the same transform on perturbed and control arms or the subtraction is meaningless. **Evidence strength (faithful):** The most on-point benchmark — Ahlmann-Eltze & Huber 2023 (*Nat Methods*), comparing 22 normalization/transformation pipelines — found the *simple* CP/log1p-then-PCA approach is **competitive with** the more sophisticated Pearson-residual and latent-state methods on the tasks tested. The sc-best-practices normalization chapter cautions that a benchmark of normalization's effect across *diverse* downstream tasks is still outstanding, so the transform should be chosen and validated *per downstream task*. This is **general single-cell** evidence (embedding/DE/cell-typing), not a perturbation-prediction-specific ablation; for the LFC target here the practical implication is: **CP10k+log1p is a defensible, well-benchmarked default, and switching to residuals is a target-redefinition that needs its own validation** — consistent with this project's empirical preference for CP10k+log1p pseudobulk LFC. Lause 2021 and Hafemeister 2019 establish *why* residuals work and where (rare-cell / HVG selection — see Lever 4), not that they improve perturbation labels.

## Use when
- You hypothesize the default flattens a signal a model-based transform would surface, and you will validate the swap.
- A handful of high-count genes appear to dominate the cosine/loss (variance not stabilized).
- You have a depth covariate (`UMI_count`, `coverage`) and want explicit depth-aware modeling.

## Do not use when / cautions
- CP10k+log1p already validates well — don't redefine the label for its own sake.
- You need a literal "fold-change" interpretation — Pearson residuals don't provide one.
- Counts are very low and the NB overdispersion is uncertain — residuals can over-amplify low-count genes.
- You cannot apply the *identical* transform to both perturbed and control arms.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: raw counts in `layers['counts']`; depth covariates `UMI_count` and `coverage` available for depth-aware transforms.
- **Frangieh21 (Cas9 KO · covariate_transfer)**: raw counts present; `UMI_count` available as a depth covariate.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: raw counts present; **no mito field**, so library size (derived from counts) is the only available technical covariate for depth-aware choices.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: raw counts present; library size derivable from counts; apply the transform after escaping-cell filtering and aggregation.

## Procedure
1. On the **TRAIN split only**, start from `layers['counts']` (raw integer UMIs).
2. Recompute `X` with the candidate transform (CP10k+log1p default / scran / Pearson residuals), using the **same code path** for perturbed and control cells.
3. Order matters: apply after the control-matching (Lever 1) and aggregation (Lever 2) choices so the LFC is built on the transformed scale.
4. Recompute the pseudobulk LFC target on the new scale.
5. A/B the candidate transform against CP10k+log1p on the validation metric; adopt only on a clear, validated win.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit paired with rank ≈ 0.5 = mode collapse).
- Mean–variance check: after the transform, per-gene variance should be roughly decoupled from mean expression (variance stabilized).
- Inspect low-count genes for residual over-amplification (a known Pearson-residual failure when overdispersion is mis-set).

## Failure modes
- Different transforms (or parameters) applied to perturbed vs control arms → meaningless subtraction.
- Pearson residuals over-amplify low-count genes, injecting noise the cosine then chases.
- Switching the transform without re-validating — silently redefines the label and the metric in lockstep.
- Assuming general-single-cell benchmarks transfer 1:1 to perturbation-LFC quality; they are suggestive, not perturbation-specific.

## Evidence / sources
- Ahlmann-Eltze & Huber 2023, *Nature Methods* 20:665–672, "Comparison of transformations for single-cell RNA-seq data" (22-pipeline benchmark; log1p+PCA competitive). https://doi.org/10.1038/s41592-023-01814-1
- Lause, Berens & Kobak 2021, *Genome Biology* 22:258, "Analytic Pearson residuals for normalization of single-cell RNA-seq UMI data." https://doi.org/10.1186/s13059-021-02451-7
- Hafemeister & Satija 2019, *Genome Biology* 20:296, "Normalization and variance stabilization … using regularized negative binomial regression" (sctransform). https://doi.org/10.1186/s13059-019-1874-1
