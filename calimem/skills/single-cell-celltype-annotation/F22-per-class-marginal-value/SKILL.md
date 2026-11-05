# Lever F22 — Per-class marginal value and learning curves

## One-line decision
Use this lever before any allocation decision — how many cells a class needs is measurable inside the training pool at no evaluation cost, and once you know where each class's curve flattens, allocation stops being a heuristic you sweep and becomes a quantity you read off.

## Lever metadata
- **Group**: F — Budget & measurement economics
- **Strength**: Core
- **Acts on**: the per-class allocation of a fixed budget, informed by an in-pool measurement — realized as **selection of training rows**. Costs no evaluation iteration: the curves are measured by fitting the frozen recipe inside the training pool.
- **Evidence quality**: Learning curves are one of the oldest and most reliable empirical regularities in supervised learning, and measuring them here is exact rather than inferred. What the in-pool curve cannot tell you is where the *cross-domain* curve saturates, and the two need not agree — the in-pool curve is a lower bound on how much data a class needs, not an upper one.

## What the agent does
For each class, holds the rest of the training set fixed, varies that class's cell count over a grid (say 25 / 50 / 100 / 200 / 400 / all), refits inside the pool, and records that class's F1 at each point. The result is a per-class curve. Allocation then follows a single rule: **spend the marginal cell where the curve is steepest, stop spending where it is flat.** Under a per-class-averaged metric the slope must be read in metric units — every class contributes one equal share of macro-F1 regardless of its size, so a class that is still climbing is worth the same per unit of climb whether it has 25 cells or 2,500.

## The biology, explained
Cell types are not equally hard, and their difficulty has nothing to do with their abundance. A type defined by a few high-expression markers separates from a handful of examples and its curve is flat almost immediately; a type that sits on a continuum with its neighbour — a progenitor and its descendant, two activation states of the same lineage — needs many examples to pin down a boundary that is genuinely narrow. Abundance in a tissue reflects biology and dissociation efficiency, not separability. That is why size-based allocation heuristics (cap the big ones, floor the small ones, temper by a power) get the answer only by accident: they are proxies for a curve nobody measured.

## Why it improves the training data / prediction
Under a fixed budget every kept cell displaces another, so allocation is the one decision that is always being made, whether or not it is examined. Sweeping it on the evaluation set is expensive — each point costs an iteration and lands in the noise between neighbouring settings — while the same shape can be traced in-pool for free at much finer resolution. Reading the curves first turns several evaluation iterations of blind sweeping into one informed allocation. It also answers the question no sweep can: whether a class is failing because it is under-allocated at all, or because more of it does not help, which are two completely different diagnoses with different remedies.

## Use when
- Before the first allocation change, so the sweep is guided rather than blind.
- When per-class F1 is uneven and you need to know whether the weak class is starved or unlearnable.
- After a composition lever wins, to find how far it goes without spending iterations on the tail of its own sweep.

## Do not use when / cautions
- **The in-pool curve is measured within one domain.** A class can saturate in-pool and still be starved cross-domain, because the query asks a harder question of the same boundary. Treat the in-pool saturation point as the minimum, not the answer.
- Varying one class while holding the rest fixed changes the total count, which itself affects the fit. Either hold the total constant by compensating elsewhere and say where, or accept and report the confound.
- The curve for a class near the support floor is estimated from very few points and is mostly noise; a flat curve there means "not measurable", not "saturated".
- Do not convert curves into an allocation without checking the floor and the exact-count constraint; the optimum of an unconstrained rule is usually infeasible.

## Procedure
1. Fix everything except one class's count; choose a grid spanning from near the floor to the class's full availability.
2. Fit in-pool with the frozen recipe at each grid point, recording that class's F1 and, separately, the effect on the other classes — a class can improve at another's expense.
3. Read each curve's flat region; note both the saturation point and the slope below it.
4. Allocate to slope, subject to the floor and the exact-count budget, and record the curves alongside the allocation so a later iteration can revisit the reasoning rather than re-run the sweep.

## Validation checks
- Each curve is reported with the total-count confound stated (held constant, or not, and how).
- Classes flagged into three groups — still climbing, saturated, not measurable — and the allocation is checked against that grouping.
- The final allocation satisfies floor and exact-count exactly.

## Failure modes
- **Domain-blind saturation**: in-pool flatness taken as a licence to starve a class that the query finds much harder.
- **Single-class tunnel vision**: a class's own curve improves while it degrades two neighbours, and only the first was measured.
- **Noise read as a curve**: a class near the floor produces a flat, meaningless line that is interpreted as saturation.
- **Curve without constraint**: an allocation derived from slopes that cannot be realised under the floor or the exact budget.

## Evidence / sources
- Cortes C, Jackel LD, Solla SA, Vapnik V, Denker JS 1994, *Learning curves: asymptotic values and rate of convergence*, **NIPS**. (the shape and its regularity)
- Perlich C, Provost F, Simonoff JS 2003, *Tree induction vs. logistic regression: a learning-curve analysis*, **JMLR** 4:211–255. (learning curves as a decision tool between options)
- Figueroa RL, Zeng-Treitler Q, Kandula S, Ngo LH 2012, *Predicting sample size required for classification performance*, **BMC Medical Informatics and Decision Making** 12:8. (fitting and extrapolating a curve to answer "how many do I need")
- Japkowicz N & Stephen S 2002, *The class imbalance problem: A systematic study*, **Intelligent Data Analysis** 6(5):429–449. (why imbalance interacts with class separability rather than acting alone)
- Abdelaal T, et al. 2019, *A comparison of automatic cell identification methods for single-cell RNA sequencing data*, **Genome Biology** 20:194. (per-class performance varies far more than per-class abundance does)
