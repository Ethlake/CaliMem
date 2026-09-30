# Lever P11 — Rank-anchor retention — thin the dense middle, keep the tails

## One-line decision
Use this lever when the budget forces a cut on the label axis: take the cut from the **dense middle** of the score distribution and keep the extremes intact — the deliberate inverse of the package's most reliably harmful lever.

## Lever metadata
- **Group**: P09–P13 — Model-conditioned and multi-column selection (**not in the package's sweep**)
- **Evidence strength (as measured by the package)**: strong (derived from the package's own 8-of-8 measured result)
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: Unusually for an unmeasured lever, this one's prior is not a literature analogy — it is the mirror image of a measurement with unanimous sign. `drop_dead_variants` is negative on all four assays for both models and more negative the more it deletes; the mechanism the package gives for that harm implies directly where the *redundant* rows are instead. That is a stronger starting point than any of the null levers had. It is still a prediction, not a result.

## What the agent does
Estimates the density of the training score distribution, then removes rows preferentially from the high-density interior while leaving the upper and lower tails untouched, until the exact budget is met.

## The mechanism, explained
Spearman is computed over the **whole** score range. That is the fact that makes `drop_dead_variants` fail: deleting the bottom deletes part of what the model is asked to order, and it removes the anchor that fixes where the rest of the ranking sits. The harm is dose-responsive — −0.042 to −0.154 on `aa_property_ridge` at q=0.20/0.35 — which is what a load-bearing region looks like when you remove it.

Run that argument forwards instead of backwards. If the extremes are load-bearing because they anchor the rank scale, then the *redundant* rows are wherever many rows carry nearly the same rank information — the mode of the score distribution. Removing one row from a dense interior band changes the ordering that band supports very little; removing one from a sparse tail changes the range.

This is not `balance_score_bins` under another name, and the difference is the reason that lever was deleted. Levelling every bin down to the median bin's count deletes from the tails as well, and deletes enough rows to cost a 480-dimensional fit its capacity — measured at −0.025 to −0.072 on `esm2_ridge`. This lever cuts only inside the dense region and leaves the tails whole.

## Why it improves the training data / prediction
Every other label-axis lever in this package spends budget by thresholding the score, and all of them measured null or harmful. This one spends budget by *density* while preserving the score's range — it is the only way to take a large cut on the label axis that does not shorten what the metric measures. Under a 50% budget the cut has to come from somewhere; the argument here is that the mode is where it costs least.

## Use when
- The budget forces a large cut and you have already checked that the score distribution has a distinct interior mode.
- §P01's result is in the calibration file and you want to test its converse rather than re-test it.
- You are on a capacity-limited model (see the capacity gate at the top of `_index/SKILL.md`) and need a cut that does not concentrate the retained rows.

## Do not use when / cautions
- **Check where the pile-up is first.** `blat_ecolx` has a genuine floor pile-up — 808 of 2,894 training rows, 27.9% — so on that assay the "dense region" and the "bottom tail" overlap, and thinning the mode *is* `drop_dead_variants` wearing a different name. On the other three the bottom is a smooth tail and the mode is interior. This is a per-assay check, not a principle.
- Thinning the mode narrows the interior's representation, which is the region a rank metric spends most of its pairs on. Take the cut gently and bracket it rather than assuming monotonicity.
- Do not combine with §P10 in one iteration — coverage and anchoring pull opposite ways on the same rows, and a combined move cannot be attributed.

## Procedure
1. Plot or tabulate the training score density; identify the mode and confirm it is interior (this is the check that decides whether the lever is legal on this assay).
2. Define the tails to protect — a fixed quantile from each end, or the pile-up region if one exists.
3. Remove rows from the interior in inverse proportion to local density until the budget is exact.
4. Record the protected fraction and the resulting score range, and compare the retained range with the canonical range.

## Validation checks
- Exact row count; retained `DMS_score` **range** is essentially unchanged versus canonical (this is the property the lever exists to preserve — check it, do not assume it).
- Non-zero `DMS_score` variance and the other package floors hold.
- ≥30 positions survive: thinning by score can accidentally empty a position whose variants are all mid-range.

## Failure modes
- Applying it on `blat_ecolx` without checking the pile-up, and re-deriving `drop_dead_variants`.
- Defining the tails so wide that the lever becomes a no-op at the required budget.
- Reporting the retained *count* instead of the retained *range* as evidence the anchors survived.

## Evidence / sources
Derived from the package's own measurement of `drop_dead_variants` (`agent_docs/curation_actions.md` §1) and its stated mechanism — Spearman over the whole range — together with its explanation of why the Wittmann et al. result does not transfer to this objective. The contrast with `balance_score_bins` uses that lever's measured deltas in §3 of the same document.
