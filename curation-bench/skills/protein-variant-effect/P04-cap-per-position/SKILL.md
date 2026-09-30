# Lever P04 — `cap_per_position`

## One-line decision
Keep at most *k* variants per residue position, spending the budget on breadth rather than
depth. Measured at k=10 and k=6.

## Lever metadata
- **Group**: Protein variant-effect curation
- **Evidence strength (as measured by the package)**: strong
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: this card's verdict is not a prior — it is a **measurement** the package
  made on the shipped cohorts, with the deltas reproduced under **Measured effect** below. A
  verdict of `null` means the effect was inside the measured noise band on those cohorts; it does
  not prove the mechanism is inert under a different budget, model, or implementation.

## What the agent does
Keep at most *k* variants per residue position, spending the budget on breadth rather than
depth. Measured at k=10 and k=6.

## The mechanism, explained
Sruthi & Prakash (above) found that "a training set having representation from
every position in the protein is much more valuable than having all substitutions at a few sites", and
that position-based scans at a fixed budget did *worse* than random sampling.

## Why it improves the training data / prediction
The measured split between the two models is a **capacity** result, not a biological one: the 480-dimensional embedding ridge needs rows to estimate its coefficients and is hurt badly by losing depth, while the 57-dimensional property ridge barely notices. That generalises past this lever — it sets how aggressively *any* row-dropping rule may be applied on a given model, which is what the capacity gate in `_index/SKILL.md` turns into a decision rule. The lever itself cannot add position coverage here, because canonical train already covers every training position; capping only trades depth away for nothing.

## Use when
- The mechanism above is plausible on *your* cohort and you have a data observation that
  motivates it, not just the name of the lever.
- You are deliberately re-testing a `null`/`harmful` verdict under a changed base or a changed
  implementation — say so, and say what changed.

## Do not use when / cautions
The honest reading is that this lever cannot *add* position coverage here — the canonical
training set already covers every training position — so it only removes depth. `aa_property_ridge`
barely notices (57 features, cheap to estimate); `esm2_ridge` is hurt badly (480 features, needs the
rows). It confirms Sruthi & Prakash's finding in a weak sense — you can discard half the depth and lose
nothing on a low-dimensional model — without producing a gain.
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
