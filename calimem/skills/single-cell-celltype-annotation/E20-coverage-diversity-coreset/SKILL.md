# Lever E20 — Coverage & diversity coresets

## One-line decision
Use this lever when the budget cut is large and random sampling would reproduce the class's density profile — select cells that *span* each class's region (farthest-point sampling, medoids, stratified cluster coverage) so that rare sub-states survive the cut, instead of selecting cells that concentrate where the class is already dense.

## Lever metadata
- **Group**: E — Model-based cell scoring
- **Strength**: Established
- **Acts on**: train-only expression and `obs['cell_type']` — realized as **selection of training rows**. Unlike §E17–§E19 the criterion is geometric and uses the label only to stratify, so it is the one lever in this group that is nearly label-free.
- **Evidence quality**: Coreset and prototype-coverage selection is a well developed area with formal guarantees for some objectives, and it is the standard answer to "subsample without losing the tail". Whether coverage beats density-preserving sampling for a *reference-based annotation* task under a fixed budget is not established and is the thing to test.

## What the agent does
Within each class, treats the kept-cell choice as a covering problem rather than a sampling problem. Common realizations: **farthest-point sampling** (greedily add the cell furthest from everything already chosen); **k-medoids / k-means medoids** (cluster the class, keep one or more real cells per cluster); **density-inverse sampling** (probability inversely proportional to local density). All produce a subset whose spread approximates the class's full extent using far fewer cells. Row selection only; no synthetic or averaged cells, which the invariants forbid anyway.

## The mechanism, explained
A random half of a class is, in distribution, the same shape as the class — including the fact that most of its mass sits in the dominant sub-state. Halving therefore halves the rare sub-states too, and a sub-state that was represented by a handful of cells can vanish entirely. For a classifier, the consequence is not symmetric: the dominant mode was already estimated well and gains little from more cells, while the lost mode may be the part of the class the query domain actually contains. Coverage selection deliberately breaks proportionality *within* a class — it is the within-class analogue of what §B7 does between classes, and it can be applied while leaving the between-class allocation untouched.

## Why it improves the training data / prediction
Under a fixed budget, coverage buys representation of the class's extremes at the cost of precision about its centre. Where a class is multimodal — a lineage with an activated and a resting state, a cell type split across differentiation stages — the modes are often what distinguishes it from its neighbours in a shifted domain, and losing one is unrecoverable by any later lever. **Evidence strength: strong for the sampling property, unproven for the annotation objective.** Note that this lever is in direct tension with §E17's core selection and with §E18's confidence ranking: those concentrate the budget where the class is well modelled, this one spends it where the class is sparse. Testing one tells you about the other, and running both without noticing the conflict produces an incoherent subset.

## Use when
- The cut is deep (a large fraction of a class is being dropped) and the current fill is random.
- A class is visibly multimodal, or is known to span states, stages, or donors.
- Prior probes suggest the failure is a *missing* part of a class rather than a noisy one.

## Do not use when / cautions
- **Revert if** the selection loads up on the extreme tail — farthest-point sampling is maximally attracted to outliers, doublets, and failed captures, which is exactly what §D13/§D14 are about. A coverage rule with no outlier guard is an outlier-collection rule.
- Distances are meaningless in the wrong representation; see §E21 before trusting any geometric criterion.
- Coverage within a class does not help a class whose problem is that it has too few cells at all — that is §B8's floor, not this.
- Do not mix coverage and core selection inside one class without saying which fraction each got; the resulting subset has no interpretable property.

## Procedure
1. Choose the representation and metric (§E21) and verify it is not dominated by depth or by one high-abundance gene family.
2. Per class, run the coverage rule to the class's budget, optionally after trimming an outlier fraction to blunt the tail attraction.
3. Record the rule, the metric, and any trim — a coverage subset is not reproducible from the budget alone.
4. Report the kept set's within-class spread and the number of distinct clusters retained, against the same statistics on the full class.

## Validation checks
- Per-class counts exact; floor respected.
- Within-class spread of the kept set is close to the full class's, not merely large.
- The number of populated clusters (under a fixed clustering of the full class) is preserved, which is the actual property being bought.
- The kept set is checked against the low-quality tail: if coverage selected mostly extreme-depth cells, the geometry is measuring the assay, not the biology.

## Failure modes
- **Outlier magnetism**: the greedy rule spends the budget on the least representative cells in the class.
- **Metric artifact**: distances dominated by library size, so "coverage" reduces to "a range of sequencing depths".
- **Silent conflict**: applied on top of a core-selection incumbent, cancelling it, with the net effect indistinguishable from random.
- **Cluster instability**: the clustering used for medoids is itself unstable, so the "covered" modes change between runs and the subset is not reproducible.

## Evidence / sources
- Sener O & Savarese S 2018, *Active Learning for Convolutional Neural Networks: A Core-Set Approach*, **ICLR**. (coverage as the selection objective, with a covering bound)
- Gonzalez TF 1985, *Clustering to minimize the maximum intercluster distance*, **Theoretical Computer Science** 38:293–306. (the farthest-point / k-centre greedy and its guarantee)
- Kaufman L & Rousseeuw PJ 1990, *Finding Groups in Data: An Introduction to Cluster Analysis*, Wiley. (medoids: representatives that are real data points)
- Garcia S, Derrac J, Cano JR, Herrera F 2012, *Prototype Selection for Nearest Neighbor Classification: Taxonomy and Empirical Study*, **IEEE TPAMI** 34(3):417–435. (coverage-preserving vs boundary-preserving families side by side)
- Luecken MD & Theis FJ 2019, *Current best practices in single-cell RNA-seq analysis: a tutorial*, **Molecular Systems Biology** 15:e8746. (why within-class structure is expected in this data)
