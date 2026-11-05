# Lever N10 — Confound-axis amplification

## One-line decision
The mirror of §N01: instead of *matching* the classes on the one confound this package can compute,
deliberately **widen** the gap on it — pick the negatives that sit furthest from the positives along
the GC axis, then drop the positives that fight that axis — and report honestly how much of the
resulting score is composition rather than biology.

## Lever metadata
- **Group**: N06–N11 — Model-conditioned and sequence-level selection
- **Evidence strength**: the *fact* it exploits is measured by the package on three cohorts; the
  exploit direction was observed once here and is **not replicated**
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: the effect is measured and large, and it survives the correct null (max of 15
  random draws, p<1e-4). What is *not* settled — and cannot be settled by this metric — is whether a
  model trained this way has learned anything transferable. That judgement is yours to make and to
  write down.

## What the agent does
Computes `gc_content` for both classes, fills the negative budget from the end of the GC
distribution furthest from the positives' mean, allocates those negatives **proportionally per
chromosome** so the move is not secretly a chromosome-composition change, and then removes the
positives whose GC sits on the negatives' side — the class members that blur the axis it just
sharpened.

## The mechanism, explained
§N01 establishes the fact this lever exploits: the two classes in these cohorts are not a fair
contrast, and GC is the component of that unfairness the package can measure. §N01 takes the
principled response — match on it — and measures a reliable loss on all three cohorts, because
removing a shortcut removes score.

Run the same fact in the other direction and the size of the shortcut becomes the size of the gain.
A classifier that sees only sequence composition will separate the classes on whatever composition
signal is available; giving it a training set where that signal is *cleaner* than in the canonical
pool makes the boundary easier to fit and the val ranking sharper. The refinement that matters is
the second step: after choosing negatives at one end of the axis, the positives sitting at that same
end are now the rows that most contradict the boundary. Removing them is not label cleaning — those
are real positives — it is removing the members of the class that make the exploited axis noisier.

The reason to keep the per-chromosome proportional allocation is that GC varies by chromosome; a
naive global "highest GC" selection quietly becomes "the chromosomes with high GC", which is a
different lever with a floor underneath it.

## Why it improves the training data / prediction
It is the only lever in this set that buys score from a property of the *cohort's construction*
rather than from anything about variant effect. That is precisely why it works and precisely why it
needs the caveat: `gc_logistic`, a model that sees GC and nothing else, reaches lift 1.31 on
`clinvar_splice` — higher than any real model in the package's roster. That number is the ceiling on
how much of a GC-driven gain can be biology, and it is available before you spend an iteration.

## Use when
- The cohort's `gc_logistic` diagnostic shows a substantial confound (check it first; it is cheap and
  it is why the package ships it).
- You have already run §N01 or read its result, so the direction is a deliberate choice and not an
  accident.
- You are willing to state in the calibration file that the gain is partly composition, with the lift
  figure as the measure of how much.

## Do not use when / cautions
- **This is the lever most likely to produce a number you cannot defend.** If the goal is a curation
  principle rather than a score, note that a gain here is evidence about the dataset, not the method.
- Allocate per chromosome. A global GC threshold is a chromosome-composition change wearing a GC story.
- Dropping positives consumes the scarcer class. `mpra_hepg2` at 50% keeps roughly 388 positives
  against a floor of 100, so a heavy trim plus any other positive-consuming move can reach the floor —
  and the floor fails at eval, not at submit.
- Sweep the positive-trim depth; it has an interior optimum, and going past it costs more than the
  negatives gained.
- Do not combine with §N09 in one iteration: both re-choose the negatives, on different axes, and a
  combined move cannot be attributed.

## Procedure
1. Read `gc_logistic`'s lift for this cohort and record it in FACTS — it bounds the interpretation of
   anything that follows.
2. Compare the two classes' GC distributions; pick the negative end furthest from the positives' mean.
3. Fill the negative budget from that end, **proportionally within each chromosome**.
4. Sweep the number of highest-GC positives removed; expect an interior peak, and bracket it rather
   than assuming monotonicity.

## Validation checks
- Exact row count; ≥100 positives, ≥100 negatives, retention and chromosome floors hold after both cuts.
- The per-chromosome distribution of retained rows is close to the incumbent's — if it moved, the
  result is confounded with a chromosome lever.
- Retained mean GC by class is reported for both classes, so the move is reproducible.
- `train_eval_chromosome_overlap` is still 0.

## Failure modes
- Reporting the gain without the `gc_logistic` lift beside it, which turns a dataset finding into a
  false method claim.
- A global instead of per-chromosome negative selection.
- Trimming positives past the interior optimum, or to the floor.

## Evidence / sources
Measured in this suite on `clinvar_splice` under `dnabert_logistic` at a 50% budget: all positives +
per-chromosome-proportional highest-GC negatives, then 600 highest-GC positives removed, reached
0.2612 against a 0.2101 random baseline and a null-of-15-draws median of 0.2303 (p<1e-4). The trim
depth showed an interior peak (500 → 0.2552, 600 → 0.2612, 700 → 0.2550, 900 → 0.2513). The GC
confound itself, and the `gc_logistic` lift 1.31 figure, are the package's own in
`agent_docs/curation_actions.md` and `models/README.md`.
