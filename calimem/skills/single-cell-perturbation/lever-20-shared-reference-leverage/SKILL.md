# Lever 20 — Shared-reference leverage & precision economics
## One-line decision
Use this lever when the budget is split between control cells and perturbed cells — the control estimate enters *every* target's label, so its error is correlated across the whole prediction set, while its precision saturates as `1/n_control`; past a few hundred well-matched controls the marginal cell is worth far more in a perturbed group than in the control pool.

## Lever metadata
- **Group**: F — Reference & estimator
- **Strength**: Core
- **Acts on**: which control cells are kept and how many, relative to the perturbed budget — realized as the control/perturbed split of a fixed cell budget. Distinct from lever 1, which asks *whether the controls are the right controls*; this asks *how many of them you need and what the rest of the budget buys instead*.
- **Evidence quality**: The variance argument is elementary and exact — a mean's standard error falls as `1/sqrt(n)`, so the marginal precision of the reference decays while the marginal precision of a per-perturbation estimate does not (each perturbation has its own, much smaller, n). The empirical size of the resulting gain on a given metric is not established, and the floor below which the reference becomes unstable is dataset-specific.

## What the agent does
Treats the control pool and the perturbed pool as two populations competing for one budget, and moves the split deliberately instead of inheriting it. Concretely: measure how the control pseudobulk changes as controls are subsampled (its own convergence curve), find the point past which it stops moving, and re-spend everything above that point on perturbation coverage or per-perturbation depth. The same logic applies within the control pool: controls that are representative of the control distribution contribute more to a stable reference than controls drawn from its tails.

## The biology, explained
Every label in this task is a contrast: a perturbed group's profile minus a shared baseline. Biologically the baseline is supposed to represent "the same cells, unperturbed" — the ambient state, the culture condition, the batch chemistry. That state is one population, sampled many times, so its mean is a low-variance quantity: a few hundred cells already pin down a per-gene average across ~2,000 genes far more tightly than the tens of cells that typically back a single perturbation. The asymmetry is structural, not incidental: the control is estimated once and reused, while each perturbation is estimated once and used once.

## Why it improves the training data / prediction
Error in the reference does not average out across targets — it is the *same* error added to every one of them, so it rotates the entire set of label vectors in a correlated way that no amount of per-perturbation data can undo. That gives reference precision unique leverage: it is the only quantity in the pipeline whose improvement improves all targets at once. It also gives it unique cost-efficiency in the other direction: once the reference has converged, additional control cells buy nothing while the same cells spent on a thin perturbation group buy a first-order improvement in that target's label. **Evidence strength: the variance argument is exact; the empirical optimum split is dataset-specific and must be walked, not assumed.**

## Use when
- The seed or incumbent split allocates a large share of the budget to controls without justification.
- Many perturbation groups are near their minimum support (lever 10) while controls are abundant.
- A composition lever has been settled and the open question is where the remaining budget goes.

## Do not use when / cautions
- **There is a floor.** Below it the reference becomes noisy and every label degrades together — the same leverage that makes this lever cheap makes over-cutting expensive. Find the floor by watching the reference converge, not by watching the score.
- If controls must be *matched* per covariate cell (lever 1), the floor applies **per stratum**, not globally: a global count that looks ample can leave one stratum with a handful of controls.
- Cutting controls to representative cells only (nearest the control centroid) narrows the reference's spread as well as its mean; if any downstream statistic uses control *variance* — an E-distance, a significance gate — that statistic is now computed against a narrowed distribution.
- Do not confuse this with lever 1's question. A contaminated control is not fixed by having more of it, and a precise reference to the wrong baseline is precisely wrong.

## Procedure
1. Subsample the control pool at several sizes, recompute the control pseudobulk, and record the distance between successive estimates. The curve flattens; note where.
2. Check the same curve **within each covariate stratum** that the harness aggregates over, not only globally.
3. Move the freed budget to whichever perturbed axis is most starved — coverage (lever 12) or per-perturbation support (lever 10) — and say which, so the two effects are separable.
4. Record the final control count per stratum, not just in total.

## Validation checks
- Control pseudobulk stability at the chosen count is reported, not assumed.
- Per-stratum control counts listed; no stratum below its own floor.
- The perturbed side's gain is attributed: which perturbations gained cells, and how many were below minimum support before and after.

## Failure modes
- **Over-cut reference**: every label degrades together and the failure looks like a global model problem rather than a reference problem.
- **Stratum starvation**: the global control count is fine and one covariate cell has almost none, so that cell's targets carry a badly estimated baseline.
- **Narrowed control distribution**: representativeness selection collapses control spread, silently changing any variance-based gate downstream.
- **Confounded attribution**: controls cut and perturbed coverage expanded in the same iteration, so which of the two moved the score is unknown.

## Evidence / sources
- Lun ATL & Marioni JC 2017, *Overcoming confounding plate effects in differential expression analyses of single-cell RNA-seq data*, **Biostatistics** 18(3):451–464. (why the baseline's structure propagates into every contrast)
- Squair JW, et al. 2021, *Confronting false discoveries in single-cell differential expression*, **Nature Communications** 12:5692. (replicate structure and the cost of a poorly estimated baseline)
- Peidli S, et al. 2024, *scPerturb: harmonized single-cell perturbation data*, **Nature Methods** 21:531–540. (control/perturbed structure across screens)
- Cochran WG 1977, *Sampling Techniques*, 3rd ed., Wiley. (allocation of a fixed sample budget across strata with unequal variance — the classical form of this trade)
