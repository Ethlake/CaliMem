# Lever 9 — Effect-strength / significance gating
## One-line decision
Use this lever when weak/null perturbations inject zero-effect label noise and inflate the model's "predict no change" behaviour. Treat lightly / avoid when effects are known to be strong across the board (e.g. CRISPRa) — then it only prunes a small ineffective tail.

## Lever metadata
- **Group**: C — Perturbation & guide selection
- **Strength**: Established
- **Acts on**: `perturbation` / `guide_identity` (grouping), `layers['counts']`, control/NTC label, per-cell depth & batch covariates
- **Evidence quality**: demonstrated-for-perturbation-prediction (E-distance ranks strength in scPerturb; SCEPTRE fixes calibration on real screens; downstream-score lift is strongly motivated but more inferred than head-to-head benchmarked)

## What the agent does
For every perturbation, compute its effect size vs control with the **E-distance** (energy-statistics effect size), test whether it is distinguishable from control noise (the **E-test** permutation test, or **SCEPTRE** when starting from raw guide-cell assignments), and **drop perturbations statistically indistinguishable from control**. Options: (a) scPerturb E-distance + Monte-Carlo E-test in PCA space; (b) SCEPTRE low-MOI (NB GLM score test, label-permutation null) for Frangieh21; SCEPTRE high-MOI (conditional randomization, skew-t) otherwise. Always condition on per-cell depth/batch/%mito and standardize cell counts first (see lever 10).

## The biology, explained
A genetic perturbation is only learnable if it actually moves the cell's transcriptome; many do not (inefficient guide, non-essential gene in that cell type, compensation). The **E-distance** treats the perturbed cells and control cells as two point clouds and scores their separation as 2×(mean between-group distance) − (mean within-perturbation) − (mean within-control), using squared-Euclidean distances in PCA space (scPerturb: 50 PCs on 2,000 HVGs) with the bias-corrected estimator. It is large only when the perturbed cloud is genuinely shifted, not merely more dispersed. The E-test shuffles perturbed/control labels to build a null. **SCEPTRE** conditions on per-cell technical covariates (depth, batch, %mito), removing the confound where deeper-sequenced cells both express more genes and are more likely called perturbed — yielding calibrated p-values where naive NB/Wilcoxon/KS tests are frequently miscalibrated.

## Why it improves the training data / prediction
Gating removes target labels whose ground-truth delta is statistically zero. Keeping them (a) injects label noise (the model is penalized for not reproducing unpredictable control-level fluctuations) and (b) inflates metrics — a "predict no change" model scores high cosine on a no-effect target for the wrong reason. **Honest evidence strength:** the E-distance is *demonstrated* in scPerturb to rank perturbation strength and act as a usable filter, and SCEPTRE is *demonstrated* to fix calibration on real CRISPR screens; both are directly prediction-relevant. That dropping these targets *raises a downstream predictor's score* is strongly motivated and standard practice but is more an inference from QC than a benchmarked result — treat the magnitude as task-dependent. OP3 corroborates the stakes: across six methods, prediction-error residuals correlated with the number of DE genes (models predict "no change" better than real responses), so weak perturbations bias metrics toward the trivial baseline.

## Use when
- Weak/null perturbations are plausibly present (non-essential targets, drug×dose dilution, KO screens with escapers).
- You can validate curation: NTC-vs-NTC pairs should give ~uniform p-values; positive controls should be recovered (SCEPTRE calibration gate — see lever 16 / A1).
- Cosine fit looks high while rank metrics sit near chance (possible mode collapse onto no-effect targets).

## Do not use when / cautions
- Effects are uniformly strong (Norman19 CRISPRa) — expect only a small ineffective tail pruned.
- Cell counts are not yet standardized — the raw E-distance is inflated at low counts; subsample first (lever 10).
- You would apply it across the train/test boundary — TRAIN cells only; never re-gate test perturbations.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: group by `guide_identity`; gate singles and combos. CRISPRa effects are typically strong, so this mostly prunes a small ineffective tail.
- **Frangieh21 (Cas9 KO · covariate_transfer)**: group by `sgRNA`; condition the E-test (or SCEPTRE low-MOI) *within* each of the 3 immune conditions.
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: group cells by `gRNA_id`/`guide_number` → gene; E-distance per (gene × drug × dose) vs matched controls. No native %mito, so condition on depth/batch only.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: group by `guide`; the provided `mixscale_score` is a per-cell strength estimate that can pre-filter before E-testing per (TF × cytokine).

## Procedure
1. On the **TRAIN split only**, standardize cell counts per perturbation (subsample to a common floor; see lever 10).
2. Embed in PCA space (e.g. 50 PCs on ~2,000 HVGs) from `layers['counts']`-derived normalized data.
3. For each perturbation group, compute bias-corrected E-distance vs the matched control/NTC cloud, conditioning within covariate strata (immune condition / drug×dose) where present.
4. Run the E-test (label-shuffle null) or SCEPTRE (covariate-conditioned null); collect p-values.
5. Drop perturbations not distinguishable from control at the chosen threshold; record kept/dropped for audit.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- NTC-vs-NTC control pairs should give ~uniform p-values (mean |LFC| ≈ 0, few false discoveries); if not, control matching / depth handling (A1, lever 16) is miscalibrated — fix before gating.
- Positive-control targets should be recovered as significant.

## Failure modes
- Over-aggressive thresholds drop real-but-modest effects, shrinking coverage (interacts with lever 12).
- Skipping count standardization makes the E-distance ranking reflect cell number, not biology.
- Applying a single global threshold across heterogeneous conditions (drug×dose) mis-gates diluted strata.

## Evidence / sources
- Peidli, Green, Shen, et al. (2024), *scPerturb*, Nature Methods 21:531-540. https://doi.org/10.1038/s41592-023-02144-y (E-distance, E-test).
- Székely & Rizzo (2013), *Energy statistics*, J. Stat. Plan. Inf. 143(8):1249-1272. https://doi.org/10.1016/j.jspi.2013.03.018 (energy-distance definition).
- Barry, Wang, Morris, Roeder, Katsevich (2021), *SCEPTRE*, Genome Biology 22:344. https://doi.org/10.1186/s13059-021-02545-2.
- Barry, Roeder, Katsevich (2024), *SCEPTRE at low MOI*, Genome Biology 25:124. https://doi.org/10.1186/s13059-024-03254-2 (relevant to Frangieh21; covariate conditioning).
- Open Problems — Perturbation Prediction (OP3), NeurIPS 2024 D&B. https://proceedings.neurips.cc/paper_files/paper/2024/file/24c4d51f3ef48dd2dbab78243ecb26a1-Paper-Datasets_and_Benchmarks_Track.pdf (residuals correlate with #DE genes).
