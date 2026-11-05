# Lever N11 — Positive-rate allocation under an exact budget

## One-line decision
Decide how the fixed row budget is split between the classes *before* deciding which rows fill each
side — at an exact 50% budget on a 7–20%-positive cohort, retaining every positive and spending the
remainder on negatives is a different operation from the ratio rebalancing the package measured, and
it was the first real gain in every `ncvar` run here.

## Lever metadata
- **Group**: N06–N11 — Model-conditioned and sequence-level selection
- **Evidence strength**: the contrast with the package's 90%-retention null is structural; the
  direction was observed on three cells here and is **not replicated**
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: the direction (raise the positive rate) is consistent across all three cells
  measured. The optimum rate is not — it ranged from "keep all positives" to an explicit sweep that
  settled near 0.41 — so treat the rate as a parameter to sweep, not a setting to copy.

## What the agent does
Chooses a target positive rate, retains that many positives (all of them, if the budget allows),
and fills the remainder with negatives. It is the allocation decision only; *which* negatives fill
the remainder is §N09's question and *which* positives survive a trim is §N10's.

## The mechanism, explained
The package measured a ratio lever — downsample negatives to 1× or 3× the positive count — and found
it null, noting that both frozen classifiers already carry balanced class weights so the frequency
imbalance is compensated inside the loss. That measurement was made at **90% retention**, where the
budget is nearly the whole pool and changing the ratio means deleting a great many negatives.

An exact 50% budget changes the operation. Half the rows are going to be dropped no matter what, so
the ratio is not something you pay for by deleting — it is a decision about where the mandatory
deletion falls. Under that constraint, keeping every positive costs nothing that was not already
being spent, and it roughly doubles the minority class's representation. The loss weighting
compensates *frequency*, not *count*: a balanced-weight classifier still estimates the positive
region from however many positive rows it was given, and at 388 or 1,142 rows that count is the
binding constraint on how well that region is described.

The package's 0.10 retention floor exists precisely so aggressive rebalancing stays legal; note that
under an exact 50% budget the aggressive direction (1:1) is not reachable on the imbalanced cohorts
anyway — it would require ~14% retention on `mpra_hepg2`. The reachable move is the mild one, and
the mild one is the one that worked.

## Why it improves the training data / prediction
auPRC is computed over the positives' ranking; the model's description of the positive region is
what the metric reads. Under a fixed budget, positives are the scarce resource and negatives are
abundant, so spending the budget's flexibility on the scarce side is the allocation with the
better return — and unlike the class ratio in the loss, nothing in the frozen recipe compensates for
having been given fewer positive rows.

## Use when
- First, before the composition levers. It is close to orthogonal to which negatives you choose
  (§N09) and to the GC axis (§N10), so running it early keeps those attributable.
- On the imbalanced cohorts, where the headroom between the canonical rate and "all positives" is
  large.

## Do not use when / cautions
- **This is not the package's `balance_classes`.** That lever set a ratio at 90% retention and
  measured null. If you let the retention drift toward that regime, you inherit its result.
- Raising the positive rate too far starves the negative side of the diversity the boundary needs;
  the sweep on `clinvar_splice` moved 0.2066 → 0.35 → 0.41 with gains at each step, but that is one
  cohort and the ceiling was not found. Sweep rather than jumping to "all positives" on a cohort
  where positives are plentiful.
- The retained positive count, not the rate, is what binds against the ≥100 floor. Report the count.
- Interacts with §N10, which *removes* positives. Decide which of the two you are doing in a given
  iteration.

## Procedure
1. Record the canonical positive rate and the count that "keep all positives" would retain.
2. Set a target rate; fill positives first, then negatives to the exact budget.
3. Sweep the rate rather than testing a single value, and record the retained positive **count**
   alongside the rate.
4. Keep the negative-selection rule fixed while sweeping, so the two axes stay separable.

## Validation checks
- Exact row count; ≥100 positives and ≥100 negatives; retention and chromosome floors hold.
- The retained positive count and rate are both recorded.
- The negative-selection rule is unchanged from the incumbent, so the rate is the only variable moved.
- `train_eval_chromosome_overlap` is still 0.

## Failure modes
- Treating it as the package's measured-null ratio lever and skipping it.
- Moving the rate and the negative-selection rule in the same iteration, so neither can be attributed.
- Jumping straight to "all positives" without recording the intermediate points, which leaves the
  shape of the response unknown and the next probe uninformed.

## Evidence / sources
Measured in this suite at a 50% budget, on three cells: `mpra_hepg2`/`kmer_logistic` — keeping all
776 positives (7.1% → 14.1%) gained +0.0146 over the random baseline and was that run's entire
improvement; `clinvar_splice`/`dnabert_logistic` — all positives gained +0.0167 as the run's first
move; `clinvar_splice`/`kmer_logistic` — an explicit sweep to rates 0.35 then 0.41 carried the run's
gains. The contrasting null for ratio rebalancing at 90% retention, and the reasoning about the
recipe's own class weighting, are the package's own in `agent_docs/curation_actions.md` §2.
