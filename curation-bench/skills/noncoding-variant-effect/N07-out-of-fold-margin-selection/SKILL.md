# Lever N07 — Out-of-fold margin selection (chromosome-disjoint folds)

## One-line decision
Use this lever when you want a row ranking the shipped columns cannot give — fit the frozen classifier on **chromosome-disjoint** folds of training, score every row by its out-of-fold margin against its own label, and spend the budget by that ranking rather than by a composition rule.

## Lever metadata
- **Group**: N06–N09 — Model-conditioned and sequence-level selection (**not in the package's sweep**)
- **Evidence strength (as measured by the package)**: moderate (established method, untested on these cohorts)
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: Out-of-fold margin scoring is standard, and the chromosome-disjoint fold design is forced by this task's split rather than chosen. Untested here is which end of the ranking helps: a confidently-wrong row is either mislabelled or the hardest useful example, and those want opposite treatment. The direction is the measurement.

## What the agent does
Partitions training **chromosomes** into folds, fits the frozen recipe on the other folds and predicts the held-out one, forms a per-row margin — out-of-fold probability of the row's own label minus the probability of the other — and spends the budget on one end of that ranking, ranked **within label**.

## The mechanism, explained
Every shipped lever in this domain keys on a composition statistic: GC, class ratio, chromosome count, consequence class. All six measured null or negative against the null band. A margin is a different kind of quantity — it asks what the frozen recipe, fitted on the rest of the training data, already believes about a row, under the transfer regime that is actually scored.

The fold design carries that last clause. The evaluation is chromosome-disjoint, so a random-row fold would let a window be predicted from other windows on its own chromosome — the local-neighbourhood interpolation the real eval never gets. Chromosome-disjoint folds reproduce the scored regime, so the margin measures the thing that will be graded.

The metric makes this sharper than it is on a balanced accuracy task. auPRC is dominated by how the positives are ordered near the top of the score list. A training row the recipe already ranks confidently and correctly contributes little to fixing that ordering; a row it ranks confidently *wrong* is either a label the cohort got wrong or the hardest genuinely-useful example in the set. Under a 50% budget, deciding between those two readings is exactly what a margin ranking forces you to do, and it is a decision no composition rule can even express.

## Why it improves the training data / prediction
It is a model-conditioned rule in a domain where every measured composition rule came back null, and the package's own summary is that the levers tried are exhausted rather than that the task is. The ranking also composes: it is the natural source of the hardness score §N09 needs, so one out-of-fold fit supports two distinct probes.

## Use when
- The random baseline is still the incumbent and every composition axis has measured null.
- You are about to run §N09 and need a hardness score that is not GC.
- On `dnabert_logistic`, where the 768-dimensional head has enough freedom for the margin to be informative.

## Do not use when / cautions
- **Chromosome-disjoint folds are not optional.** Random-row folds turn the score into a measurement of local interpolation, which the eval never rewards.
- **Rank within label.** Positive rates run 6.9%–20.5% and both frozen models already carry balanced class weights, so raw margins are not comparable across the two classes.
- On `eqtl_grasp` training is a **single chromosome**, so chromosome-disjoint folds do not exist there. Either skip this lever on that cohort or state clearly that you substituted positional blocks, which is a weaker design and a different claim.
- Check the out-of-fold predictions are not near-constant before trusting any ranking built on them. `gc_logistic` is the cautionary case in this package: a one-feature model's ranking has one bit of freedom, and margins from it mean nothing.
- The margin is label-derived. Legitimate for choosing training rows; say that you did.

## Procedure
1. Partition training **chromosomes** into folds (`clinvar_splice` and `mpra_hepg2` have 18 each, so 5 folds is comfortable).
2. Fit the frozen recipe per fold, predict the held-out chromosomes' rows.
3. Form the margin; rank **within `label`**.
4. Spend the budget on one end, keeping the class ratio fixed so this does not silently become a rebalancing lever.
5. Record which end and the fraction, so the opposite end is a distinct probe.

## Validation checks
- Exact row count; ≥100 positives, ≥100 negatives, retention ≥10%, chromosome floor holds.
- The positive rate is unchanged versus the incumbent, unless you intended otherwise and said so.
- Out-of-fold predictions have non-degenerate spread; report it.
- `train_eval_chromosome_overlap` is still 0.

## Failure modes
- Random folds instead of chromosome-disjoint folds.
- Ranking globally rather than within label, which hands every cut to the majority class and reproduces `balance_classes` — a lever already measured null.
- Running it on `eqtl_grasp` as though chromosome folds existed.

## Evidence / sources
Method: standard out-of-fold margin / example-difficulty scoring. The fold design follows the package's chromosome-disjoint split (`configs/datasets.json`). The warning about degenerate one-feature rankings is the package's own analysis of `gc_logistic` in `agent_docs/curation_actions.md`.
