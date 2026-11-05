# Lever 19 — Adaptive class / pathway balancing
## One-line decision
Use this lever as a gentle, permissive hedge when the training mix is *extremely* imbalanced across perturbations (or pathways) and that imbalance is plausibly degrading the model. Do NOT over-tune; avoid **static inverse-frequency weighting** entirely (it amplifies the noisier rare-perturbation estimates), and skip rebalancing when imbalance is mild — raw data quantity per perturbation tends to dominate accuracy.

## Lever metadata
- **Group**: E — Hygiene defaults
- **Strength**: Hygiene
- **Acts on**: perturbation-class sizes — the `obs` label fields (`guide` / `sgRNA` / `guide_identity` / `gRNA_id`); pathway balancing additionally needs an external gene-set mapping (not an `obs` field)
- **Evidence quality**: not-prediction-proven (mixed/cautionary — PerturBench shows imbalance *degrades* models but does NOT show any rebalancing scheme recovers the lost accuracy; static class weights are explicitly not recommended)

## What the agent does
On the **TRAIN cells only**, when the mix is imbalanced across perturbations (or across perturbation **pathways** — groups of genes/perturbations in the same biological process), rebalance **only via the adaptive/online form**: a balancing signal updated *during* training from the model's own state — e.g. per-perturbation loss/difficulty, a sampling scheduler that drifts from imbalanced toward balanced, or example-level reweighting estimated against a held-out set — rather than a fixed, precomputed inverse-frequency weight. **Static class-weighting is deliberately NOT a default here**: it is contested for this task because raw data *quantity* per perturbation tends to dominate accuracy, and naively up-weighting rare perturbations amplifies their noisier estimates.

- *Perturbation class* = all cells sharing one perturbation label (e.g. all cells where gene X was knocked down). Classes are imbalanced because some guides recover thousands of cells and others only a handful — low guide efficiency, dropout, toxicity.
- *Pathway* = a set of genes that jointly carry out a function (e.g. an immune-signaling or cell-cycle pathway). Pathway balancing rebalances at the level of these biological groups rather than individual genes, on the rationale that many perturbations are near-redundant within a pathway.
- *The hazard*: a rare perturbation's average effect is estimated from few cells, so its log-fold-change vector is **high-variance/noisy**; up-weighting it (static reweighting) hands the model a louder but less reliable target — which is why static inverse-frequency weighting is the failure mode this lever exists to avoid.

## Why it improves the training data / prediction
Mechanism (when it helps): *adaptive* balancing can help when imbalance is extreme, because dynamic difficulty-/loss-aware resampling and reweighting can outperform fixed inverse-frequency weighting — it does not commit up front to over-emphasizing classes that turn out to be noise-dominated (ART 2025; Dynamic Curriculum Learning; Ren et al. 2018 learning-to-reweight). **Honest evidence for perturbation prediction: mixed and cautionary.** PerturBench (2024) shows performance improves with more training data and that *increasing imbalance degrades models* (notably the linear baseline), framing imbalance as a dataset-suitability criterion and pointing to curation/oversampling as mitigations — but it does **not** demonstrate that any rebalancing scheme actually recovers the lost accuracy, and it warns that quantity per perturbation is a primary driver. This is hygiene, not a reliable accuracy lever: rebalance only adaptively, keep it gentle, treat it as a hedge against pathological imbalance, and never use static class weights as a default. Over-aggressive rebalancing up-weights rare, noisy perturbations and injects their high-variance LFC targets into training.

## Use when
- Imbalance is **extreme** (orders-of-magnitude spread in cells-per-perturbation, e.g. dominant singles vs scarce combos).
- You can run an **adaptive** scheme (loss/difficulty-aware sampler, drift-to-balanced scheduler, or validation-guided reweighting).
- A held-out set is available to estimate example/class importance online.
- PerturBench-style diagnostics suggest imbalance is degrading the model (notably a linear baseline) rather than data quantity alone.

## Do not use when / cautions
- Imbalance is mild — leave it alone; quantity per perturbation tends to dominate accuracy.
- You would reach for **static inverse-frequency weights** — explicitly not recommended; they amplify noisy rare perturbations.
- Rare perturbations are noise-dominated (few cells, high-variance LFC) — up-weighting them harms more than helps.
- Keep it **gentle** and never apply across the train/test boundary; this is a hedge, not a tuned accuracy lever.
- No reliable held-out signal exists to drive the adaptive scheme — without it you collapse back toward static weighting, the very thing to avoid.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562 · real mito)**: class axis = `guide_identity` (237 single- and two-gene-combo perturbations; combos are intrinsically rarer — a natural imbalance axis).
- **Frangieh21 (Cas9 KO · covariate_transfer · real percent_mito)**: class axis = `sgRNA` (249 KOs); `MOI`/`UMI_count` are quality covariates that inform "effective" class sizes.
- **McFaline23 (CRISPRi · covariate_transfer · NO mito field)**: class axis = `gRNA_id`/`guide_number` (529 KOs across 3 GBM lines × 5 drugs × 3 doses — the cell grid is also imbalanced across the drug/dose covariates).
- **Jiang24 (CRISPRi · covariate_transfer · real percent.mito)**: class axis = `guide` (219 TF-KOs); `mixscale_score` can gate to cells with confirmed knockdown, refining "effective" class sizes before rebalancing.

## Procedure
1. On the **TRAIN split only**, tabulate cells per perturbation class from the label field; quantify imbalance (e.g. max/min ratio, entropy).
2. Rebalance **only if imbalance is extreme**; otherwise stop.
3. Choose an **adaptive** mechanism: difficulty-/loss-aware resampling, a sampler that drifts imbalanced→balanced over training, or validation-guided example/class reweighting (Ren et al. style). Never precompute static inverse-frequency weights.
4. Where a strength covariate exists (Jiang24 `mixscale_score`), optionally gate to effective cells first so class sizes reflect real signal.
5. (Optional) For pathway balancing, map gene labels to an external gene-set resource and rebalance at the pathway level; keep it gentle.
6. A/B against no rebalancing on the validation metric; keep only if it helps.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- Confirm rebalancing did not inflate the influence of rare, noisy perturbations at the expense of well-estimated ones.
- Verify the validation metric actually improves vs the unbalanced baseline — if not, drop the lever (it is a hedge, not a guaranteed gain).

## Failure modes
- Static inverse-frequency weighting amplifies rare-perturbation noise — louder but less reliable targets, degrading the fit.
- Over-aggressive resampling over-represents scarce combos/KOs whose LFC is high-variance, injecting noise into TRAIN.
- Rebalancing mild imbalance wastes effort and can hurt, since data quantity per perturbation is a primary accuracy driver.
- Pathway balancing with a wrong/incomplete gene-set mapping rebalances along a spurious axis.

## Evidence / sources
- Wu Y, Frangieh CJ, et al. / PerturBench team (2024), *PerturBench: Benchmarking ML Models for Cellular Perturbation Analysis*, arXiv:2408.10609. https://arxiv.org/abs/2408.10609 (performance scales with training-data quantity; imbalance degrades models — esp. linear — motivating curation/oversampling but not demonstrating recovery).
- *ART: Adaptive Resampling-based Training for Imbalanced Classification* (2025), arXiv:2509.00955. https://arxiv.org/abs/2509.00955 (adaptive/difficulty-aware resampling vs static reweighting).
- Ren M, Zeng W, Yang B, Urtasun R (2018), *Learning to Reweight Examples for Robust Deep Learning*, ICML / PMLR 80. https://proceedings.mlr.press/v80/ren18a/ren18a.pdf (online, validation-guided adaptive reweighting — the canonical alternative to static class weights).
