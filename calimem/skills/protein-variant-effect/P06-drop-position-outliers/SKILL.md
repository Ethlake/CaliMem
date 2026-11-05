# Lever P06 — `drop_position_outliers`

## One-line decision
Within each position, drop variants whose score deviates more than 2 sd from that position's
median.

## Lever metadata
- **Group**: Protein variant-effect curation
- **Evidence strength (as measured by the package)**: moderate (a proxy)
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: this card's verdict is not a prior — it is a **measurement** the package
  made on the shipped cohorts, with the deltas reproduced under **Measured effect** below. A
  verdict of `null` means the effect was inside the measured noise band on those cohorts; it does
  not prove the mechanism is inert under a different budget, model, or implementation.

## What the agent does
Within each position, drop variants whose score deviates more than 2 sd from that position's
median.

## The mechanism, explained
A crude stand-in for the strongest quality filter in the DMS literature —
dropping variants with high estimated standard error ([DiMSum](https://doi.org/10.1186/s13059-020-02091-3),
[Enrich2](https://doi.org/10.1186/s13059-017-1272-5)). That filter is **not implementable here** because
ProteinGym ships no read counts or standard errors (see the last section), so this substitutes
within-position dispersion for measurement error.

## Why it improves the training data / prediction
The card's value is the negative result plus its explanation. Within-position dispersion was meant to stand in for the measurement-error filter that the DMS literature supports and this package cannot implement (no read counts, no replicates, no standard errors). It does not substitute: a variant far from its position's median is usually a *real* effect — that is what a functionally important residue looks like — so the filter removes signal rather than error. If you want a defensible stand-in for measurement error, use the model's own out-of-fold disagreement (§P09), which at least measures something about learnability rather than about biology.

## Use when
- The mechanism above is plausible on *your* cohort and you have a data observation that
  motivates it, not just the name of the lever.
- You are deliberately re-testing a `null`/`harmful` verdict under a changed base or a changed
  implementation — say so, and say what changed.

## Do not use when / cautions
Negative on 7 of 8 cells. The proxy is not a good one: a variant far from its position's
median is usually a *real* effect (that is what a functionally important residue looks like), not a
mismeasurement.
- Any curation must still satisfy the exact row budget **and** the package's composition floors,
  which are checked at eval time — a lever that pushes past a floor fails there, not at submit.
- The verdict above was measured at the parameter values in the table. A different parameter is
  a different measurement, not a refutation of the table.

## Procedure
1. Reproduce the package's diagnosis on your own pool first (the statistic the rule keys on).
2. Apply the rule as a single change on top of the current incumbent; keep the budget exact.
3. Record the parameter value you used — the measured table is indexed by it.

## Validation checks
- Exact row count; the package's composition floors hold after the cut.
- The quantity the rule keys on actually moved in the intended direction in the curated set.
- The leakage guard for this domain is still 0.

## Failure modes
- Applying the rule without the observation that motivates it — the package's tables show most
  of these levers are null on the shipped cohorts, so an unmotivated application is a coin flip
  that costs an iteration.
- Reading a `null` verdict as "safe to stack": null means no measured effect, and stacking two
  nulls can still move the composition past a floor.

## Evidence / sources
Reproduced from the package's own `agent_docs/curation_actions.md`, which carries the primary
citations inline for this lever. The measured deltas above were produced by the package authors
on the shipped cohorts under the frozen recipe.
