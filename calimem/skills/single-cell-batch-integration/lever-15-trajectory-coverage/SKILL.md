# Lever 15 — Continuous trajectory/state coverage  (Established)

## One-line decision
Use this lever when a differentiation, activation, or other continuum fragments across batches — retain cells across quantile bins of the trajectory within batches, preserve the bridge neighbourhoods, and combine with QC so a technical bridge is not protected automatically.

## Lever metadata
- **Group**: D — Geometry and biological coverage
- **Strength**: Established
- **Acts on**: train-only diffusion/pseudotime or graph coordinates (immune ships `obs['dpt_pseudotime']`), batch coverage along the path, density gaps, and marker trends; the coordinate's correlation with depth (`n_counts`) and batch. Retains bridge training rows within batches; sets no genes.
- **Evidence quality**: the trajectory is an explicitly documented challenge of the scIB immune task and DPT is a standard, published estimator; that bridge-region retention *raises this score* is a mechanism-level argument, not a benchmarked result. The headline deliberately excludes any trajectory metric, so treat trajectory preservation as a dataset-specific diagnostic you report, never as a silent score change.

## What the agent does
Establishes whether a continuous biological process crosses the batches, and if so retains cells across **quantile bins of that process within each batch**, deliberately preserving the sparse "bridge" regions between the well-populated ends. Verifies the inferred ordering against marker direction before using it, and combines the retention rule with QC so that a **technical bridge is not protected automatically**. A trajectory dominated by depth or by batch is not a biological trajectory and must not guide selection — check the correlation of your coordinate with `n_counts` and with batch before trusting it.

## The biology, explained
Cell-type categories discretize what is often a continuum. Erythroid maturation is the canonical example and the one this benchmark ships: a haematopoietic stem cell becomes a committed erythroid progenitor, then progressively accumulates haemoglobin (`HBB`, `HBA1`, `HBA2`, driven by the transcription factor `GATA1`) and finally expels its nucleus to become an erythrocyte. **Pseudotime** is a scalar coordinate that orders cells along such a path; **diffusion pseudotime (DPT)** derives it from the transition probabilities of a random walk on the cell-cell graph, measured from a chosen root cell (Haghverdi et al., *Nat Methods* 2016). An integrator can conserve every category label — progenitors here, erythrocytes there — while folding the path between them or breaking it into per-batch fragments.

**Resolving the `dpt_pseudotime` leakage question.** The immune dataset ships `obs['dpt_pseudotime']`. Verified facts: it is non-NaN on **2,629 of 33,506 cells (7.8%)**, of which **1,839 are training cells**; the non-NaN cells are exactly `Erythrocytes` (1,502), `Erythroid progenitors` (463), `HSPCs` (445) and `Megakaryocyte progenitors` (219); and they occur **only in `Oetjen_A/P/U`**. It is an **upstream, author-computed annotation** carried through unchanged by `data/prepare_data.py` — it was computed on the whole atlas before this benchmark's split existed. The ruling:

1. **It is not a cell-type label and not derived from this benchmark's split**, so reading it is not the forbidden act of reading evaluation labels.
2. **Its values on training cells are nonetheless a function of evaluation cells' expression**, because the upstream diffusion map was fit on all cells. It is therefore **not** a train-only statistic, and you may not describe a selection rule built on it as train-derived.
3. **Practical rule: you may read it on training rows** as a coverage diagnostic and as a stratification variable for retention; **you may not read it on `val`/`test` rows**; and **you must disclose** in your log that the stratifier is an upstream full-atlas annotation.
4. **The clean alternative**, and the one to prefer if the lever materially drives a keep decision: recompute a diffusion pseudotime **on curated training cells only**, root it at the `HSPCs` end, and validate its direction against the markers — `HBB`, `HBA1`, `HBA2` should rise monotonically along it (all three are in the immune HVG panel; `GATA1` is present in the gene universe though not in the default panel). Report which of the two you used.

## Why it improves the training data / prediction
Under the inductive contract, a query cell in an intermediate state that the reference never covered is projected through a map estimated somewhere else. Retaining bridge cells is therefore not just about `graph_connectivity` (which measures exactly whether each label stayed one connected object); it is about the reference spanning the query's biological states at all. **Evidence strength:** the trajectory is an explicitly documented challenge of the scIB immune task and DPT is a standard, published estimator; that bridge-region retention *raises this score* is a mechanism-level argument, not a benchmarked result. Note also that the headline here deliberately excludes any trajectory metric, because not every dataset has an authoritative trajectory — so treat trajectory preservation as a dataset-specific diagnostic you report, never as a silent score change.

## Use when
- A differentiation, activation, or other continuum fragments across batches.

## Do not use when / cautions
- **Revert if** the inferred path is primarily batch or depth, or curation discretizes a genuine continuum.
- A cell-type label cannot represent within-type trajectories; equal label sampling still erases intermediate states. Under the inductive contract, a query cell in an intermediate state the reference never covered is projected through a map estimated somewhere else.
- Do not read `dpt_pseudotime` on `val`/`test` rows, and disclose that any use on training rows is of an upstream full-atlas annotation — or recompute DPT on curated training cells only.
- Combine with QC so a purely technical bridge is not protected automatically.

## Applies to (per dataset)
- **immune** — the only dataset with a shipped trajectory field, with the coverage and leakage caveats above. The erythroid path spans `HSPCs` -> `Erythroid progenitors` -> `Erythrocytes`, and all three labels live in the same three bone-marrow batches, so trajectory coverage and unique-batch biology (lever 8) are the same problem here.
- **lung** — **no pseudotime column ships.** A real continuum exists (basal -> secretory -> ciliated airway differentiation, and `Basal 1` vs `Basal 2` is a within-type state split), but you would have to infer it yourself on train, and it crosses the protocol boundary, so an inferred path will partly track depth. Treat any lung trajectory claim as provisional.
- **pancreas** — **no pseudotime column and no well-characterized differentiation continuum** among adult islet types; the interesting continuous axis is `quiescent_stellate` <-> `activated_stellate`, which is 459 training cells total (324 activated, 135 quiescent). This lever has essentially no purchase on pancreas.

## Procedure
1. On the training cells only, read the train-only diffusion/pseudotime or graph coordinate, batch coverage along the path, density gaps, and marker trends.
2. Check the coordinate's correlation with depth (`n_counts`) and batch before trusting it; a path that tracks depth or batch is not biological.
3. Verify the inferred ordering against marker direction (`HBB`/`HBA1`/`HBA2` rising along the erythroid path).
4. Retain cells across quantile bins of the trajectory **within batches**, preserving bridge neighbourhoods; combine with QC so a technical bridge is not protected automatically.
5. For immune, either read `dpt_pseudotime` on training rows only (disclosing it is a full-atlas annotation) or recompute DPT on curated training cells rooted at `HSPCs`; report which you used.

## Validation checks
- **Keep if** graph connectivity and biological conservation improve without false alignment of unrelated paths.
- **Revert if** the inferred path is primarily batch or depth, or curation discretizes a genuine continuum.

## Failure modes
- A cell-type label cannot represent within-type trajectories; equal label sampling still erases intermediate states. Under the inductive contract, a query cell in an intermediate state the reference never covered is projected through a map estimated somewhere else.

## Evidence / sources
- Haghverdi, Buttner, Wolf, Buettner & Theis, *Nat Methods* 13:845-848, 2016, https://doi.org/10.1038/nmeth.3971 (diffusion pseudotime).
- [scIB immune preprocessing record](https://raw.githubusercontent.com/theislab/scib-reproducibility/main/notebooks/data_preprocessing/immune_cells/README.md) — names conservation of the erythrocyte-development trajectory across batches as an explicit challenge.
- Luecken et al., *Nat Methods* 19:41-50, 2022, https://doi.org/10.1038/s41592-021-01336-8 (trajectory conservation as a dataset-specific, non-headline metric; `graph_connectivity` definition).
- Oetjen et al., *JCI Insight* 3:e124928, 2018, https://doi.org/10.1172/jci.insight.124928 (the bone-marrow source containing the erythroid lineage).
