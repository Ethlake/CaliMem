# Lever N06 — Within-train sequence redundancy pruning

## One-line decision
Use this lever when the budget is tight and you want it spent on distinct sequence — measure how many training windows share long exact k-mers with **other training windows**, keep one representative of each redundant group, and release the freed slots to windows nothing else covers.

## Lever metadata
- **Group**: N06–N09 — Model-conditioned and sequence-level selection (**not in the package's sweep**)
- **Evidence strength (as measured by the package)**: moderate (the package measures the cross-split version of this and states the mechanism; the within-split consequence is unmeasured)
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: The package ships a direct measurement of the phenomenon across the split boundary and states its cause plainly. The within-training numbers quoted below were measured here, on canonical train, not by the package — they are reproducible from the shipped parquet in a few lines and should be re-derived rather than trusted.

## What the agent does
Scans canonical training windows for shared exact k-mers (k=32 is the package's own choice), groups windows that share one, keeps a representative from each group, and spends the released budget on windows with no k-mer partner. All sequences are already exactly unique, so this operates below the level of exact deduplication.

## The mechanism, explained
The package ships `benchmark_evidence/cross_split_homology.json` and states the point in its own header: a chromosome-disjoint split guarantees no shared **locus**, not novel **sequence**, because repeats and paralogous elements recur across chromosomes. Measured train→eval at k=32: 5.7% of `clinvar_splice` val windows, 11.6% of `mpra_hepg2`, and **34.1%** of `eqtl_grasp`.

The same cause has a consequence inside the training split that the package does not measure. If repeats recur across chromosomes, they recur within them too, so a fraction of the training rows are near-copies of each other and the **effective** sample size is below the row count. Measured here on canonical train with a stride-8 32-mer scan: **12.3%** of `clinvar_splice` training windows, **13.5%** of `mpra_hepg2`, and **22.3%** of `eqtl_grasp` share at least one 32-mer with another training window. Exact duplication finds none of this — every sequence in all three cohorts is unique.

Both frozen models see sequence composition and nothing else: `kmer_logistic` is literally a function of canonical 4-mer frequencies, and `dnabert_logistic` is a logistic head on a mean-pooled 6-mer language model. To either of them, two windows sharing a long exact k-mer are close to the same row entered twice.

## Why it improves the training data / prediction
Almost every other lever in this domain argues that the rows it deletes are *probably* less useful. This one can demonstrate it: a window whose k-mer content is largely contained in another retained window contributes little that the retained one does not already contribute, and the released slot goes to a window nothing else covers. Under a fixed 50% budget that is the cleanest available trade — and unlike the shipped composition levers it does not touch the class ratio, the GC distribution, or the chromosome mix, so it can be attributed cleanly.

## Use when
- Early, before any composition lever — it is close to orthogonal to class ratio, GC and chromosome, so it does not confound what comes after.
- On `eqtl_grasp`, where redundancy is highest (22.3%) and the single-chromosome training split makes local paralogy the likely cause.
- When a composition lever has been settled and the remaining question is which windows fill the quota.

## Do not use when / cautions
- **Repeats are not automatically noise.** An Alu near a splice site is real context. Prune to one representative per group; do not delete the group.
- On `eqtl_grasp` the training split is a single chromosome, so redundancy is largely local. Check that pruning has not concentrated the retained rows into one region of `chr1` — the chromosome floor cannot catch that, because there is only one chromosome.
- Removing training windows that are homologous to **evaluation** windows is a *different* move. It is arguably the more honest one, and it will **lower** the score, because it removes exactly the eval rows that were reachable by memorisation. Decide which of the two you are doing and say so in the prediction; do not discover afterwards that you did both.
- k and the stride are parameters. A result at k=32 stride 1 is not a result at k=24 stride 8.

## Procedure
1. Extract k-mers (k=32, matching the package's own measurement) from every canonical training window; build a k-mer → row-id index.
2. Group rows sharing at least one k-mer; report group sizes before cutting.
3. Keep one representative per group — the choice of representative is itself a decision; picking at random is defensible, picking by label is not.
4. Fill the remaining budget from rows with no k-mer partner.
5. Verify the class floors survive: redundant groups are not label-balanced, so pruning them shifts the positive rate.

## Validation checks
- Exact row count; ≥100 positives, ≥100 negatives, ≥10% retention, and the chromosome floor (capped at what train has) all hold.
- The positive rate after pruning, reported explicitly — it will have moved, and by how much is the thing to know.
- `train_eval_chromosome_overlap` is still 0.
- The measured within-train redundancy of the *retained* set is lower than of a random subset the same size.

## Failure modes
- Deleting whole repeat families instead of thinning them, which removes a sequence class the eval still contains.
- Letting the representative be chosen by label, which turns a sequence lever into a class-balance lever.
- Conflating within-train pruning with train↔eval homology removal; they push the score in opposite directions.

## Evidence / sources
`benchmark_evidence/cross_split_homology.json` (the package's k=32 train→eval measurement and its stated cause). The within-train fractions were measured here on the shipped canonical parquets. Model featurizations: `models/__init__.py` PROVENANCE and `models/_features.py`.
