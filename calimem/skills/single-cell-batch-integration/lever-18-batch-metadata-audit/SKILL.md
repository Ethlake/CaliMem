# Lever 18 — Batch metadata and accidental-split audit  (Hygiene)

## One-line decision
Use this lever when batches with near-identical profiles appear artificially split, or a batch label conflicts with donor, study, protocol, or source identifiers — but canonical batch values are frozen, so the deliverable is a diagnostic report, never a merge or relabel.

## Lever metadata
- **Group**: E — Identity, metadata, and stability hygiene
- **Strength**: Hygiene
- **Acts on**: immutable metadata cross-tabs (`batch` against every source donor/study/protocol field), category spelling/whitespace, one-to-many mappings, and expression-based evidence produced from train only
- **Evidence quality**: metadata-correctness precondition — no publication measures "auditing batch labels" as an accuracy intervention; it prevents a mislabelled partition rather than tuning a score

## What the agent does
Cross-tabulates `batch` against every source donor/study/protocol field, inspects category strings for whitespace, spelling and coercion artifacts, and **reports** anomalies. Because canonical batch values are frozen and are part of the task definition, it does not merge, relabel or split them; at most it removes proven erroneous training cells, subject to all-batch retention.

## The biology, explained
Whitespace, spelling variants, factor coercion and concatenation errors can create accidental categories that split one real batch in two. Conversely, two similar-looking categories often encode genuinely different donors or protocols and must not be merged. Which grouping is "the batch" is a modelling decision with real consequences — and here it has already been made and frozen.

## Why it improves the training data / prediction
Changing the batch key changes the task: the batch metrics (`batch_asw`, `ilisi`, `pcr_comparison`, `batch_partition_ari`) are all defined over it, and every corrector's parameterization is indexed by it. A "gain" from relabeling is a different benchmark, not a better curation. The legitimate value here is diagnostic — knowing that the frozen key is coarse or heterogeneous tells you *why* a corrector underperforms and which nested field lever 6 should target. **Evidence strength:** this is a *metadata correctness* lever, not a biological-score lever, and it is the same class of check as lever 17. No publication measures "auditing batch labels" as an accuracy intervention, because the failure it prevents is a mislabelled experiment rather than a modelling choice: if `batch` disagrees with donor or protocol, every per-batch parameter in every corrector is estimated over the wrong partition and the score is uninterpretable regardless of what else the curation did. Treat it as a precondition to be satisfied once, not a lever to tune.

## Use when
- Batches with near-identical profiles appear artificially split, or a batch label conflicts with donor, study, protocol, or source identifiers.

## Do not use when / cautions
- Batch construction is part of the task definition; changing it changes the benchmark — and every batch metric plus every corrector's parameterization is indexed by it.
- Revert if biological factors are casually merged into "batch" or labels are rewritten to game mixing.
- Canonical batch values are frozen: do not merge or relabel them; at most remove proven erroneous train cells while all batches remain represented.

## Applies to (per dataset)
- **pancreas** — the frozen key is **heterogeneous by construction**: it is the source `tech` column, so `inDrop1` through `inDrop4` are four *donors* from one study (Baron et al.) while `celseq`, `celseq2`, `fluidigmc1`, `smarter` and `smartseq2` are five *different studies and technologies*. Nine categories, but not nine comparable things. Report this; do not "fix" it.
- **lung** — the frozen key is exactly `donor` (verified identical, 16 = 16), which is the cleanest definition in the package — but it means `protocol` (drop-seq vs 10x), the far larger effect, is *not* the batch variable. That is a property of the task, and lever 6 is where you respond to it.
- **immune** — the key mixes granularities: `10X`, `Freytag` and `Villani` are one batch per study, while `Oetjen` is split into three (`_A`, `_P`, `_U`) and `Sun` into four (`_sample1_CS` .. `_sample4_TC`). Verified one-to-many mapping from `study` to `batch`; no accidental splits, no string anomalies.
- **All three** — `validate_curated` compares every canonical `obs` column row-by-row, so any attempt to edit batch values fails the run rather than silently succeeding.

## Procedure
1. On train only, cross-tabulate `batch` against every source donor/study/protocol/chemistry/tissue field and inspect category strings for whitespace, spelling and coercion artifacts.
2. Identify one-to-many and near-identical mappings; back suspicions with train-only expression-based evidence.
3. **Report** suspected metadata defects; do not merge, relabel, or split — canonical batch values are frozen.
4. At most, remove proven erroneous training cells, keeping every batch represented.
5. Route the far larger `protocol`-vs-`donor` mismatch (lung) or `tech`-vs-`study` heterogeneity (pancreas) to lever 6, not to a relabel.

## Validation checks
- Keep if the artifact passes exact metadata comparison and the audit improves a justified cell-selection rule.
- Revert if biological factors are casually merged into "batch" or labels are rewritten to game mixing.
- Confirm every canonical batch remains represented and `validate_curated`'s row-by-row `obs` comparison passes.

## Failure modes
- Batch construction is part of the task definition; changing it changes the benchmark — and every batch metric plus every corrector's parameterization is indexed by it.

## Evidence / sources
- [scIB pipeline paper configuration](https://raw.githubusercontent.com/theislab/scib-pipeline/main/configs/reproduce_paper.yaml) - the exact batch/label keys this package freezes.
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (batch definition is part of the integration task specification).
