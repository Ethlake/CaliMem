# Lever F23 — Confusion-pair targeted budget

## One-line decision
Use this lever when per-class scores are uneven — errors do not spread evenly over classes, they concentrate in a few *pairs*, and once you know which pairs carry the error budget, curation aimed at a pair is worth far more than the same effort aimed at a class chosen by size or by its own score.

## Lever metadata
- **Group**: F — Budget & measurement economics
- **Strength**: Established
- **Acts on**: which cells are kept, chosen against the structure of the errors rather than the structure of the classes — realized as **selection of training rows**, optionally with a gene mask aimed at the same pair. The confusion structure is measured in-pool at no evaluation cost.
- **Evidence quality**: That multi-class error concentrates in a few confusable pairs is an observation so consistent it is nearly definitional, and it is directly measurable. What is not established is that pair-targeted curation beats class-targeted curation on this metric — the pair's cells belong to two classes whose other neighbours are also affected by any change you make.

## What the agent does
Builds the in-pool confusion structure — which class is predicted when class X is wrong, and with what mass — using a held-out-group or cross-validated fit rather than an in-sample one. Ranks pairs by how much of the total metric shortfall each accounts for. Then curates *for the pair*: the cells that matter are the ones near that specific boundary, the genes that matter are the ones that separate those two classes, and the budget question becomes "what improves this discrimination" rather than "which class is small".

## The biology, explained
Cell types are not equidistant. They sit in a hierarchy — lineages branch, and two types from the same branch share most of their transcriptome while differing in a handful of programs. A classifier's errors follow that structure exactly: a T-cell subtype is confused with another T-cell subtype, never with a monocyte; a progenitor is confused with the state it becomes. The rest of the confusion matrix is nearly empty, which is why an aggregate per-class view is misleading — a class with a poor score has that score *because of one neighbour*, and its cells that are far from that neighbour are already handled.

## Why it improves the training data / prediction
A per-class-averaged metric hides where the loss is. A class at 0.99 gains essentially nothing from more cells no matter how abundant or scarce it is, while the two classes sharing a contested boundary can both be lifted by the same intervention. Targeting the pair therefore buys two classes' worth of metric from one action, and it changes what the action should be: for a pair, the useful cells are the ones that disambiguate it, the useful genes are the ones differentially expressed *between those two* rather than across all classes, and the useful allocation may be asymmetric between them. Aiming at a class instead spends most of the effort on the part of that class no one was confusing.

## Use when
- Per-class F1 is uneven and the low scores are concentrated rather than spread.
- An allocation lever has been tried and helped one class while hurting another — usually a sign that the two share a boundary.
- Before spending an evaluation iteration on a class-level heuristic, since the pair structure is free.

## Do not use when / cautions
- **The in-sample confusion matrix is not the one you need.** Fit in-pool with held-out groups or folds; an in-sample matrix is nearly diagonal and tells you nothing.
- The in-pool confusion structure need not match the query's. A pair that is separable within one technology can collapse under a different chemistry, and a pair that looks contested in-pool may be fine in the query. Treat the in-pool matrix as a hypothesis about where to look.
- Curating for one pair changes both its classes' relationship to *their* other neighbours. Check the whole matrix after, not just the targeted cell.
- A gene mask built to separate two named classes is label-derived by construction; selecting genes that way and putting them in `var['curation_selected']` is exactly what the invariants forbid.

## Procedure
1. Produce an out-of-fold or leave-one-group-out confusion matrix inside the training pool.
2. Rank pairs by their contribution to the metric shortfall, not by raw counts — a large pair with a small error rate can matter less than a small pair that is failing.
3. Choose an intervention scoped to the top pair, and state it as a pair-level claim.
4. After evaluation, re-derive the matrix and check whether the targeted pair moved *and* whether any other pair worsened.

## Validation checks
- The confusion matrix used is out-of-fold, and this is stated.
- Pair ranking reported by metric contribution, with the top pair's share of the total shortfall.
- Post-change matrix compared against the pre-change one for every pair, not only the target.

## Failure modes
- **In-sample matrix**: a near-diagonal matrix leads to a target chosen essentially at random.
- **Displaced error**: the pair improves and the mass moves to a neighbouring pair, leaving the metric unchanged — visible only if the whole matrix is checked.
- **Proxy mismatch**: the in-pool contested pair is not the one the query struggles with, so a well-executed intervention lands nowhere.
- **Invariant breach**: pair-discriminative genes selected into the mask, which is label-derived feature selection.

## Evidence / sources
- Abdelaal T, et al. 2019, *A comparison of automatic cell identification methods for single-cell RNA sequencing data*, **Genome Biology** 20:194. (errors concentrate in related subtypes, not across lineages)
- Köhler ND, Büttner M, Theis FJ 2021, *Deep learning does not outperform classical machine learning for cell-type annotation*, **bioRxiv**. (per-class error structure across methods)
- Diaz-Mejia JJ, et al. 2019, *Evaluation of methods to assign cell type labels to cell clusters from single-cell RNA-sequencing data*, **F1000Research** 8:296. (which label distinctions methods actually fail on)
- Provost F & Fawcett T 2001, *Robust classification for imprecise environments*, **Machine Learning** 42:203–231. (reasoning about where a classifier's cost actually accrues rather than about aggregate accuracy)
