# Lever P13 — Joint position × substitution-severity selection

## One-line decision
Use this lever when a per-position budget has to be spent: instead of keeping *k* arbitrary substitutions at each retained position, keep the ones that **span the chemical severity range** at that position, so each site carries a contrast rather than a sample.

## Lever metadata
- **Group**: P09–P13 — Model-conditioned and multi-column selection (**not in the package's sweep**)
- **Evidence strength (as measured by the package)**: moderate (the package names this class of rule as unexplored)
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: No shipped lever conditions on more than one column, and the package closes its set by naming exactly that as the unexplored region. The severity axis itself is standard substitution biochemistry and is computable from the shipped `wt_aa`/`mut_aa` columns with no external data. What is untested is whether within-position contrast is what a position-extrapolating model needs.

## What the agent does
For each position, ranks its substitutions by a chemical distance between the wild-type and substituted residue, then fills that position's share of the budget so the retained substitutions cover the severity range rather than clustering at one end. Two columns decide each row's fate, not one.

## The mechanism, explained
A variant here is a **position** plus a **substituted residue**, and every shipped lever acts on one axis or the other. `cap_per_position` counts rows per position and is blind to which substitutions it keeps; `cap_per_mut_aa` levels residue identity and is blind to where. A cut can therefore leave a position represented entirely by conservative substitutions — chemically similar, all scoring near wild type — which says almost nothing about what makes a substitution damaging.

That matters specifically because the split is position-disjoint. The model is scored at positions it has never seen, so the only thing it can carry across is a general relationship between substitution chemistry and effect. That relationship is learnable from **contrast within a position**: the same site with a conservative and a radical substitution is the observation that isolates severity from site identity. A set that is diverse in positions but degenerate in severity at each one has spent its budget on the axis that does not transfer.

Severity is computable from what is shipped. `wt_aa` and `mut_aa` give the substitution pair; any standard property distance — hydropathy, volume, charge, or a substitution-matrix score written out as a 20×20 table — needs no external data. `aa_property_ridge` already featurizes on exactly these properties, so the axis is not foreign to the model being fit.

## Why it improves the training data / prediction
It is the cheapest rule in this set that conditions on two columns, and it targets the one thing the position-disjoint split says must generalise. Under a fixed budget it does not change how many rows each position gets — it changes what those rows are worth, which is the trade §P04 could not make because it only counted.

## Use when
- A per-position or per-stratum allocation is already in place and the open question is which substitutions fill it.
- You are on `aa_property_ridge`, where severity is literally in the feature space and the capacity budget (see the capacity gate at the top of `_index/SKILL.md`) allows a structured cut.
- A position-counting lever has been settled and you want the other axis.

## Do not use when / cautions
- **Never build the severity metric out of `DMS_score`.** That is the label; a severity score derived from it turns this lever into a relabelled score threshold and it will behave like one.
- This consumes budget per position, so it interacts with the capacity gate in `_index/SKILL.md`: at ~3 rows per feature you may not have the budget to guarantee a span at every position. Prioritise positions whose observed severity range is widest.
- The choice of property distance is a parameter. Hydropathy, volume and a BLOSUM-style score do not rank the same pairs, and a result under one is not a result under another.
- Spanning severity at every position pushes the retained set toward extreme substitutions, which overlaps §P11's tails. Do not run both in one iteration.

## Procedure
1. Build the severity metric from `wt_aa`/`mut_aa` only; write down which one you used.
2. Group training rows by `position` and rank within group by severity.
3. Fill each position's share of the budget to cover the severity range — quantile-spaced picks are a reasonable default — rather than by score or at random.
4. Confirm the exact budget and the ≥10-distinct-`mut_aa` floor, which a severity-spanning cut can push on.

## Validation checks
- Exact row count; ≥30 positions and ≥10 distinct substituted amino acids after the cut.
- The within-position severity spread of the retained set is measurably wider than a random subset of the same size — report the statistic.
- No component of the severity metric is a function of `DMS_score`.
- `eval_positions_seen_in_train` is still 0.

## Failure modes
- Letting the label leak into the severity metric, which is the failure that makes this lever silently equivalent to a score threshold.
- Spanning severity so aggressively that rare substituted residues are the only ones kept, tripping the `min_distinct_mut_aa` floor at eval rather than at submit.
- Reporting a result without naming the property distance used.

## Evidence / sources
The gap this fills is named by the package itself: `agent_docs/curation_actions.md` closes with "combinations, per-assay reasoning, and selection rules conditioned on more than one column are all unexplored". The two single-axis levers it contrasts with are §4 (`cap_per_position`) and §8 (`cap_per_mut_aa`) of the same document. Substitution property scales are standard biochemistry and are already the basis of the package's own `aa_property_ridge` featurizer.
