# Lever P01 — `drop_dead_variants`

## One-line decision
Drop training variants below the *q*-th quantile of the assay score. Measured at q=0.20 and
q=0.35.

## Lever metadata
- **Group**: Protein variant-effect curation
- **Evidence strength (as measured by the package)**: strong
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: this card's verdict is not a prior — it is a **measurement** the package
  made on the shipped cohorts, with the deltas reproduced under **Measured effect** below. A
  verdict of `null` means the effect was inside the measured noise band on those cohorts; it does
  not prove the mechanism is inert under a different budget, model, or implementation.

## What the agent does
Drop training variants below the *q*-th quantile of the assay score. Measured at q=0.20 and
q=0.35.

## The mechanism, explained
[Wittmann, Yue & Arnold](https://doi.org/10.1016/j.cels.2021.07.008)
(*Cell Systems* 12(11):1026-1045.e7, 2021) found that minimising "holes" — variants with zero or
extremely low fitness — was the single most important factor in training-set composition, improving
their optimum-finding rate ~81×. Dead is dead: ten different ways of destroying a protein give ten
measurements that all say "destroyed".

## Why it improves the training data / prediction
Spearman is computed over the **whole** score range, so the bottom of the distribution is not noise to be removed — it is part of what the model is asked to order. Deleting it shortens the range the model can calibrate against and removes the anchor that fixes where the rest of the ranking sits. That is why the harm is dose-responsive: the more of the bottom you delete, the less of the target ordering survives in training. The literature result this lever comes from optimised a different objective (finding one high-fitness variant in a combinatorial library), where the bottom of the range genuinely is dead weight. Read this card as the mechanism that makes the *inverse* move worth trying: if the extremes anchor the rank scale, the redundant rows are in the dense middle, not the tails (§P11).

## Use when
- The mechanism above is plausible on *your* cohort and you have a data observation that
  motivates it, not just the name of the lever.
- You are deliberately re-testing a `null`/`harmful` verdict under a changed base or a changed
  implementation — say so, and say what changed.

## Do not use when / cautions
Negative everywhere, and more negative the more you delete — a clean dose-response in the
wrong direction. Do not use it. Note also that only `blat_ecolx` actually has a floor pile-up (808 of
2,894 training rows, 27.9%); on the other three you are not removing a hole, you are removing the bottom
of a smooth distribution.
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
