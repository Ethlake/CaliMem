# Lever N09 — Negative-side easiness band

## One-line decision
Hold the class ratio fixed and change **which** negatives accompany the positives, choosing them by
an out-of-fold easiness ranking — and expect the optimum to be an interior *band*, not either
extreme: drop the very easiest slice and the hard tail, keep the moderate-easy middle.

## Lever metadata
- **Group**: N06–N09 — Model-conditioned and sequence-level selection
- **Evidence strength**: established method; the direction was observed on two cohorts here,
  with effects far outside the null band, but has **not been replicated**
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: the *existence* of a large effect on this axis is measured here, twice, with
  effects an order of magnitude outside the null band. What remains open is where the band's edges
  sit on a new cohort, and whether the mechanism below is the right explanation.

## What the agent does
Fixes the positive:negative ratio at whatever the incumbent uses, scores every negative by an
out-of-fold predicted probability (§N07), and fills the negative budget from a **contiguous interior
slice** of that ranking — skipping the top of the easy end and stopping before the hard tail.

## The mechanism, explained
The obvious framing for this lever is hard-negative mining: auPRC is decided at the top of the
ranked list, the negatives that matter are the ones the model ranks highest, so train on those.
**That framing is wrong here, and the runs are unambiguous about it.** Selecting the hardest
negatives collapsed the score on both cohorts it was tried on — `clinvar_splice` fell to 0.1778
from a 0.2296 baseline, and on `mpra_hepg2` the mirror probe (hardest within each label) fell to
0.0511 from 0.0977. Both are several times the measured null band. The easy direction, run as the
same experiment with the sign flipped, gained on both.

The reason the retrieval analogy fails is a difference in what is being chosen. In detection and
retrieval you re-rank a **fixed candidate pool** at inference, and hard negatives sharpen a boundary
whose calibration is set elsewhere. Here you are choosing what the model **trains on**. At a 7–20%
positive rate, a training set whose negatives are all boundary cases is not a harder version of the
task — it is a *different* task, one whose negative class no longer resembles the negatives the
model will be scored against. The boundary sharpens and the calibration that auPRC actually reads
goes with it.

But the easy end is not the answer either, and that is the second measured thing. On `mpra_hepg2`,
refining from "keep the easiest" to "drop the easiest 15–20% as well as the hard tail" moved the
score from 0.1136 to 0.1171 — the run's best, found at the last iteration. The extreme-easy
negatives are the ones no model would rank near a positive under any curation; they consume budget
and teach nothing. What is left in the middle is the part of the negative distribution that still
constrains the boundary while remaining representative of it.

## Why it improves the training data / prediction
Under a fixed budget the informative question is not how many negatives but which region of the
negative distribution they come from — and that region is a variable the frozen recipe does not
compensate for, unlike the class ratio, which both shipped classifiers already handle with balanced
weights. That is also why the ratio-based lever the package measured came back null while this one
does not: it moved the variable the loss already neutralises.

## Use when
- After §N07 has produced an out-of-fold ranking, so the easiness score costs no extra fit.
- On the imbalanced cohorts, where the negative pool is large enough that its composition is a real
  choice rather than a rounding decision.
- When a class-ratio lever has been settled as null and you want the axis it missed.

## Do not use when / cautions
- **Do not start at an extreme.** Both extremes were measured and both are worse than the interior.
  Sweep the band's lower edge (the easiest fraction dropped) rather than testing "easy" against
  "hard" as a binary.
- **Hardness computed by a model that can see the shortcut selects for the shortcut.** On
  `clinvar_splice` the GC-only diagnostic reaches lift 1.31, above every real model, so "hard" there
  is partly "GC-atypical". Say which model produced the ranking.
- Keep the ratio fixed, or this becomes the ratio lever with extra steps and inherits its null. Verify
  the retained positive rate rather than assuming it.
- Hardness from an in-sample fit is circular; take it out-of-fold (§N07).
- The band's edges are cohort-specific. A width that worked on one cohort is a starting point, not a
  setting.

## Procedure
1. Fix the positive:negative ratio to the incumbent's and record it.
2. Obtain an out-of-fold easiness score for the negatives (§N07), ranked **within label**.
3. Fill the negative budget from an interior slice: drop the easiest *f* of the ranking, then take
   the next rows in order, stopping before the hard tail. Start with *f* around 0.15–0.20.
4. Sweep *f* rather than testing endpoints, and record the retained hardness distribution so the
   next probe can move the edge rather than re-derive it.

## Validation checks
- Exact row count; the positive rate is **unchanged** versus the incumbent — this is the property
  that separates the lever from class rebalancing.
- ≥100 positives, ≥100 negatives, retention and chromosome floors hold.
- The retained negatives' easiness distribution is an interior slice, not a truncation at one end;
  report both edges.
- `train_eval_chromosome_overlap` is still 0.

## Failure modes
- Reaching for hard negatives because the retrieval literature says so. Measured twice here, and it
  is the single largest harmful move recorded in this suite.
- Letting the ratio drift, which converts this into a measured-null lever.
- Taking the easiest rows wholesale and stopping there — that leaves most of the available gain on
  the table, and it was the intermediate, not the final, result on both cohorts.
- Sourcing hardness from a GC-dominated model on `clinvar_splice`.

## Evidence / sources
The direction and the interior-band refinement were measured in this suite on `clinvar_splice` and
`mpra_hepg2` under `kmer_logistic` at a 50% budget. The redundancy of row-level rebalancing with the
recipe's own class weighting is the package's own, in `agent_docs/curation_actions.md` §2. The
`gc_logistic` lift figure is from the same document. Hard-negative mining as a technique is standard
in detection and retrieval; the argument for why it does not transfer to training-set selection is
given above and is the thing to falsify if this lever underperforms.
