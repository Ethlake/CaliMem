# Lever P10 — Featurizer-space coverage coreset

## One-line decision
Use this lever when the budget forces you to keep roughly half the rows and you want the kept half to **span the space the model actually featurizes** — select by geometry in the ESM-2 embedding or the amino-acid-property vector, by even-fill over clusters or farthest-point sampling, rather than by any shipped column.

## Lever metadata
- **Group**: P09–P13 — Model-conditioned and multi-column selection (**not in the package's sweep**)
- **Evidence strength (as measured by the package)**: moderate (established method, untested on these cohorts)
- **Acts on**: train-only rows of the curated parquet, matched on `variant_id` — realized as **dropping rows**. There is no feature mask in this domain.
- **Evidence quality**: Coreset and diversity-based subset selection are a large, surveyed family with established guarantees for preserving a design matrix's spectrum. What is untested here is whether feature-space coverage is the coverage that matters for **position extrapolation** on these four assays — and the closest shipped lever, §P04, tried to buy coverage by counting positions and could not, for a reason that does not apply to this one.

## What the agent does
Computes the model's own feature representation for every training row — the cached ESM-2 mean-pooled embedding for `esm2_ridge`/`esm2_mlp`, the substitution-property vector for `aa_property_ridge` — clusters or otherwise partitions that space, and fills the budget evenly across the partition instead of sampling rows uniformly. No column threshold is involved.

## The mechanism, explained
The evaluation positions are disjoint from the training positions, so nothing about *which* positions you keep transfers directly. What can transfer is whether the retained rows span the region of feature space that unseen positions will land in.

That is a different quantity from the one §P04 manipulated. Capping per position could not add position coverage, because canonical train already covers every training position — capping only removed depth, and on `esm2_ridge` that cost −0.158 on `blat_ecolx`. Feature-space coverage is not bounded that way: two variants at *different* positions can be near-duplicates in the embedding, and two at the *same* position can sit far apart. So there is real slack between a uniformly random half and a half chosen to span, and no shipped column can see it, because none of them knows the metric the model uses.

The geometry is also free here. The ESM-2 embeddings are already computed and cached for the run, so this is a selection rule over a matrix that already exists — the same matrix the ridge is fit on.

## Why it improves the training data / prediction
A ridge estimating 480 coefficients from ~1,400 rows is limited as much by the conditioning of its design matrix as by the row count (see the capacity gate at the top of `_index/SKILL.md`). A random half inherits the full set's redundancy; a spanning half spends the same budget on a better-conditioned basis. And on the extrapolation question specifically, this is the only lever in the set that acts on the axis the split is built around — every other one acts on a column, and columns describe the *training* positions, which are exactly the positions that will never be scored.

## Use when
- The budget is a large fraction of the pool (50% here) and the default is uniform random.
- You are on an embedding model, where the geometry is already computed and the fit is conditioning-limited.
- A composition or label-axis lever has been settled and the open question is which rows fill the quota.

## Do not use when / cautions
- **Use the featurizer the frozen recipe uses.** Selecting by ESM-2 geometry and then fitting `aa_property_ridge` is selection in the wrong space and is a different, untested claim — say which space you used.
- Diversity maximisation systematically favours outliers: farthest-point sampling picks the strangest rows first, which on a DMS assay can mean the saturated extremes. Even-fill over k-means clusters is the safer default; if you use FPS, check what it selected.
- Coverage and depth trade off. A spanning half necessarily thins the dense regions, so this interacts with §P11 — decide whether you are spanning or anchoring, and say which.
- The number of clusters is a parameter, and a measured result at one k is not a result at another.

## Procedure
1. Load the feature matrix the recipe will fit on (cached embeddings for the ESM-2 models; the property vector otherwise).
2. Partition it — k-means with k on the order of a few dozen is a reasonable start — and record the cluster sizes.
3. Fill the exact budget by drawing evenly across clusters, falling back to proportional draw where a cluster is smaller than its even share.
4. Verify the floors, then record k and the selection rule so a different k is a distinct probe.

## Validation checks
- Exact row count; ≥30 positions and ≥10 substituted amino acids survive (even-fill can starve a rare residue — check, do not assume).
- The retained set's spread in feature space actually increased relative to a random half of the same size; report the statistic you used.
- `eval_positions_seen_in_train` is still 0.

## Failure modes
- Selecting in a space the model does not use.
- Farthest-point sampling on an assay with saturated tails, which converts a coverage lever into a keep-the-extremes lever without saying so.
- Reporting a win at one cluster count as if it were a win for the mechanism.

## Evidence / sources
Method: coreset / diversity subset selection (k-center and k-means even-fill variants). The reason the position-counting version cannot work here — canonical train already covers every training position — is the package's own reading of its `cap_per_position` measurement in `agent_docs/curation_actions.md` §4.
