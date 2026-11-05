# Lever 19 — Minimum support, determinism, and stability-aware selection  (Hygiene)

## One-line decision
Use this lever when an otherwise promising filter leaves tiny groups, results vary by seed, or a threshold sits on a dense part of a distribution — it is the mandatory support layer under every other card, enforcing floors, determinism, and stability rather than tuning a score.

## Lever metadata
- **Group**: E — Identity, metadata, and stability hygiene
- **Strength**: Hygiene
- **Acts on**: retained counts by batch/type/nested group, anchor counts, selection Jaccard across deterministic subsamples, and `repeatability_band` / `overall_score_per_seed` / `metric_coverage` / `ambiguous_neighbor_fraction` in the runner JSON
- **Evidence quality**: methodological, not empirical — the support floors are a mechanical property of the estimators (ComBat cannot estimate a per-batch variance from two cells) rather than a benchmarked finding

## What the agent does
Declares floors **before** evaluating a lever, makes them sensitive to the operation being performed, marks strata with insufficient support as ineligible rather than forcing the filter on them, breaks ties by stable cell ID, fixes and records seeds, and measures selection stability on fixed train-only subsamples. Concretely: enforce the declared floors, retain every canonical batch, break ties by stable cell ID, prefer the simpler rule whose selected set is stable, and report groups ineligible for a requested filter rather than forcing it. Note the seed policy: `--seed` selects the *model recipe's* randomness only; the scorer's seed and its five clustering seeds are frozen in [`../configs/metrics.json`](../configs/metrics.json).

## The biology, explained
Every filtering lever can create small, unstable groups. Different operations need different amounts of support: a per-batch ComBat parameter needs enough cells for a within-batch variance to mean anything; a correspondence-based rule needs cross-batch neighbourhoods, not just cells; a type-preservation rule needs enough cells to estimate local structure. A batch retained by one cell would pass a mere presence test and support no experiment at all — the ComBat implementation falls back to `delta = 1` for a single-cell batch, a silent degradation with no metadata field to reveal it. That is precisely why the shipped floor is 10 rather than 1; since every canonical batch here has far more than 10 cells, the floor always binds at 10, and 10 is still nowhere near enough for a per-gene within-batch variance.

## Why it improves the training data / prediction
Unstable curation is hyperparameter search wearing a different hat, and it will not reproduce on the single locked test run. The scorer gives you the tools to check: `repeatability_band` is the spread of `overall_score` across the five frozen clustering seeds, and any gain smaller than it is noise; `metric_coverage` discloses undefined components; `ambiguous_neighbor_fraction` reveals degenerate embeddings. Note the seed policy: `--seed` selects the *model recipe's* randomness, while the scorer's seed is frozen in [`../configs/metrics.json`](../configs/metrics.json) precisely so a model reseed cannot move a published ARI or NMI. **Prefer a slightly smaller gain from a stable simple rule to a larger gain that depends on one threshold or one seed.** **Evidence strength:** methodological, not empirical. The reproducibility discipline is standard practice (Sandve et al., *PLOS Comput Biol* 9:e1003285, 2013, https://doi.org/10.1371/journal.pcbi.1003285) and the support floors are a mechanical property of the estimators rather than a finding — ComBat cannot estimate a per-batch variance from two cells whatever the literature says. No publication measures "declare floors before filtering" as an accuracy intervention; it exists so that the *other* levers' results are interpretable.

## Use when
- An otherwise promising filter leaves tiny groups, results vary by seed, or a threshold sits on a dense part of a distribution.

## Do not use when / cautions
- Unstable curation is another form of hyperparameter search and will not reproduce on the final locked run.
- A batch retained by one cell passes the presence test and silently degrades ComBat (the implementation falls back to `delta = 1` with no within-batch variance to shrink).
- Revert if a marginal gain depends on one seed, one near-arbitrary threshold, or near-empty strata.

## Applies to (per dataset)
- **All three** — the floors live in [`../configs/datasets.json`](../configs/datasets.json) `curated_artifact` (currently 25% overall retention, 10 cells per training batch, 5 per training cell type, 3-2,000 selected features) and are enforced by `validate_curated`. Read them from the config; do not hard-code them. Record package versions, the canonical file hash, the split hash, the feature-mask hash and the curated file hash — the runner emits all of them.
- **pancreas** — the binding constraint is `t_cell` (5 train cells: keep all 5) and the 25% floor (2,868 of 11,472 cells). `fluidigmc1` (638 cells overall) is the smallest batch and the least able to absorb a filter.
- **lung** — the binding constraints are `Ionocytes` (32 train cells) and batch `3` (462 cells overall); the 25% floor is 5,683 of 22,732.
- **immune** — the binding constraints are `Plasma cells` (89 train cells) and batch `Villani` (1,022 overall, and the batch with missing QC); the 25% floor is 5,864 of 23,454.

## Procedure
1. Declare floors **before** evaluating a lever, reading them from [`../configs/datasets.json`](../configs/datasets.json) `curated_artifact`; do not hard-code them.
2. Make each floor sensitive to the operation, mark under-supported strata ineligible rather than forcing the filter, and retain every canonical batch.
3. Break ties by stable cell ID and prefer the simpler rule whose selected set is stable.
4. Fix and record seeds (remember `--seed` moves only the model recipe; the scorer's five clustering seeds are frozen in [`../configs/metrics.json`](../configs/metrics.json)); measure selection Jaccard across deterministic train-only subsamples.
5. Report groups ineligible for a requested filter, and record all emitted hashes (canonical, split, feature-mask, curated file).

## Validation checks
- Keep if validator coverage is complete and gains survive the prespecified stability checks **and exceed `repeatability_band`**.
- Revert if a marginal gain depends on one seed, one near-arbitrary threshold, or near-empty strata.
- Confirm the retained composition satisfies every floor with real margin, and that `metric_coverage` is complete and `ambiguous_neighbor_fraction` is not flagging a degenerate embedding.

## Failure modes
- Unstable curation is another form of hyperparameter search and will not reproduce on the final locked run. A batch retained by one cell passes the presence test and silently degrades ComBat (the implementation falls back to `delta = 1` with no within-batch variance to shrink).

## Evidence / sources
- Johnson, Li & Rabinovic, *Biostatistics* 8:118-127, 2007, https://doi.org/10.1093/biostatistics/kxj037 (what empirical-Bayes shrinkage needs from a batch; the origin of the per-batch cell floor).
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (metric variance and multi-seed reporting).
