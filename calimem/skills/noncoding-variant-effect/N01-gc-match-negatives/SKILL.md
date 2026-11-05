# Lever N01 — `gc_match_negatives`

## One-line decision
Bin positives by GC in 0.02-wide bins; keep, for each bin, at most as many negatives as
there are positives. Drop the rest.

## Lever metadata
- **Group**: Non-coding variant-effect curation
- **Evidence strength (as measured by the package)**: strong
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: this card's verdict is not a prior — it is a **measurement** the package
  made on the shipped cohorts, with the deltas reproduced under **Measured effect** below. A
  verdict of `null` means the effect was inside the measured noise band on those cohorts; it does
  not prove the mechanism is inert under a different budget, model, or implementation.

## What the agent does
Bin positives by GC in 0.02-wide bins; keep, for each bin, at most as many negatives as
there are positives. Drop the rest.

## The mechanism, explained
The scorecard's first-named hazard: *"decoys must be matched on MAF, LD, distance-to-TSS, and
GC or the classifier learns confounders."* GC is the one of the four that **is** implementable here,
because `gc_content` is computed from the shipped window. MAF, LD and distance-to-TSS all require
external panels or annotations this package does not ship (see `prior_knowledge.md` §7).

## Why it improves the training data / prediction
This is the one card in the set where a negative delta may be the *right* answer. On `clinvar_splice` a GC-only diagnostic reaches lift 1.31 — higher than any real model — so a substantial part of the score being removed was never biology. The metric cannot tell you whether what remains is more trustworthy; that is a judgement you make and state in the calibration file. What the measurement does establish is that the shortcut was there, which is a fact about the dataset worth carrying into every other lever's interpretation on that cohort.

## Use when
- The mechanism above is plausible on *your* cohort and you have a data observation that
  motivates it, not just the name of the lever.
- You are deliberately re-testing a `null`/`harmful` verdict under a changed base or a changed
  implementation — say so, and say what changed.

## Do not use when / cautions
Negative — and this is the one case where a negative delta is arguably the *right*
outcome. Matching removes a shortcut, and removing a shortcut removes score. On `clinvar_splice` the
GC-only diagnostic scores lift 1.31, higher than any real model, so a substantial part of what is
being removed was never biology. The metric cannot tell you whether the remaining signal is more
trustworthy; that is a judgement you must make and state. What it *can* tell you is that the shortcut
was there.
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
