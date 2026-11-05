# Lever D14 — Doublet / multiplet exclusion
## One-line decision
Use this lever when a "bridge" group of training cells co-expresses mutually exclusive lineage programs (a **doublet** is one barcode that captured two cells, producing an additive mixture that lands between two classes — exactly where the decision boundary is) and sits at the high end of the depth distribution. Require joint evidence, keep it conservative, and never remove more than ~2–3% of any class.

## Lever metadata
- **Group**: D — Cell-level cleaning
- **Strength**: Established
- **Acts on**: train-only expression, `obs['ncounts']`, `obs['ngenes']`, `obs['cell_type']`, and the source axis — realized as **removal of training rows** (drop cells), never a value edit. **No doublet package is available**, so this is a *proxy*: an explicit, deterministic rule you write and record.
- **Evidence quality**: Detection is well benchmarked (`scDblFinder` ranks at/near the top in Xi & Li 2021), but the annotation benefit is inferred and the proxies available here are much weaker than the benchmarked methods — no benchmark shows a macro-F1 gain from doublet removal in reference-based annotation.

## What the agent does
Removes training cells that are physically two cells under one barcode. With no doublet package available, this must be an explicit deterministic proxy, and the only defensible form combines **at least two** independent signals: (a) an extreme upper tail of `obs['ncounts']`/`obs['ngenes']` **within source and within label**; plus (b) **conflicting lineage programs** — simultaneous, above-class-distribution expression of markers from two mutually exclusive lineages (a cell expressing both `CD79A` and `LYZ`; both `INS` and `PRSS1`). Run per source. **This is a row drop, not a value edit**: never invent a new label for such cells — they are simply removed — and never remove more than the §B8 floors allow.

## The biology, explained
In droplet protocols two cells occasionally enter one droplet and share a barcode; the rate scales with loading concentration and is typically a few percent. The result is an additive mixture of two transcriptomes, which lands *between* the two parent classes in expression space — precisely where a classifier's decision boundary is. In plate-based protocols (SMART-Seq2, Fluidigm C1, CEL-Seq) the mechanism differs (two cells sorted into one well) and the rate is generally lower. The principled detector, `scDblFinder`, simulates artificial doublets by summing random pairs of real cells and scores each real cell by its neighbourhood's artificial-doublet density — an approach that requires **counts** and a k-NN graph.

## Why it improves the training data / prediction
A doublet is a training point in the wrong place with a confident label, and it sits exactly at the boundary that most determines the classifier's decisions. Removing them tightens class regions and reduces spurious inter-class confusion. **Evidence strength: detection is well benchmarked; the annotation benefit is inferred, and the proxies available here are much weaker than the benchmarked methods.** `scDblFinder` ranks at or near the top in independent benchmarks (Xi & Li 2021), and the general claim that doublets create spurious intermediate populations is not in dispute. But: (i) no benchmark shows a macro-F1 gain from doublet removal in reference-based annotation; (ii) the count-based simulate-and-score method cannot be run on `pancreas_crosstech` at all, because the source layer is fractional; (iii) a "high counts + conflicting markers" proxy will flag genuine biology — large, transcriptionally active cells, and genuine intermediate/progenitor states — and in a 12-class problem with an 18-cell `epsilon` population, false positives are expensive. Keep it conservative, require both signals, and treat any removal above ~2–3% as evidence that the rule is wrong.

## Use when
- A "bridge" group of training cells co-expresses mutually exclusive lineage programs and sits at the high end of the depth distribution.

## Do not use when / cautions
- **Revert if** the rule preferentially calls large, activated, cycling, or genuinely intermediate/progenitor cells — the classic false positives — or removes more than ~2–3% of any class.
- The expected doublet rate scales with loading concentration and therefore with protocol, so a **fixed rate across sources is wrong by construction**; compute per source.
- The simulate-and-score method that the benchmarked tools use needs counts and **cannot run on `pancreas_crosstech` at all** (fractional source layer); any count-generative simulation is invalid there.
- The smallest classes cannot absorb *any* false-positive removals (`epsilon` 18, `mast` 25 on `pancreas_crosstech`; `CD34+` 14 on `pbmc_open_set`). A proxy hand-tuned until the metric moves is a hyperparameter search, not QC.
- The rule's reach is narrower than it looks: a "mutually exclusive lineage" test only addresses *cross-lineage* pairs. On `pbmc_open_set` it can speak to a `CD19+ B` × `CD14+ Monocyte` mixture but says nothing about `CD8+ Cytotoxic T` versus `CD8+/CD45RA+ Naive Cytotoxic` — one lineage in two states, where a doublet and a genuine intermediate are the same vector. Same on `pbmc_crossprotocol` for `CD4+ T cell` versus `Cytotoxic T cell`.


## Applies to (per dataset)
- **`pancreas_crosstech`** — mixed. The training split is inDrop (droplet, integer values), so a proxy is defensible *within training*; the deep full-length evaluation blocks are not droplet data at all, but they are not curatable anyway. Any count-generative simulation is invalid on this file. The mutually-exclusive pairs to test are the endocrine hormones against each other and against the exocrine programs — `INS`/`GCG` co-high, or `INS`/`PRSS1` co-high — but calibrate the "co-high" bar on the *ambient* level first (§D15), because `INS` is already detected in 84% of training `ductal` cells at a median 0.04% of the library, which is soup, not a doublet.
- **`pbmc_crossprotocol`** — droplet data with integer `layers['counts']`; the proxy is applicable, and the marker-conflict arm should use verified-present markers (§C12) with canonicalized symbols.
- **`pbmc_open_set`** — droplet data with integer `layers['counts']`; the proxy is applicable, and the marker-conflict arm should use verified-present markers (§C12) with canonicalized symbols.

## Procedure
1. On the **TRAIN split only**, and **per source**, compute the upper-tail distribution of `obs['ncounts']`/`obs['ngenes']` *within source and within label*.
2. In parallel, score simultaneous above-class-distribution expression of markers from two **mutually exclusive lineages** (e.g. `CD79A` + `LYZ`; `INS` + `PRSS1`), using verified-present, canonicalized symbols; calibrate the "co-high" bar above the ambient/off-class level (§D15), not above zero.
3. Require **both** signals to agree before flagging a cell; record the score and the cut.
4. Remove the flagged cells (never relabel, never create a new class), subject to the §B8 floors — treat any removal above ~2–3% of a class as evidence the rule is wrong.
5. Validate before writing (S3); keep only if implausible cross-lineage cells disappear and per-class F1 holds or improves.

## Validation checks
- **Keep if** implausible cross-lineage cells disappear and per-class F1 holds or improves.
- **Revert if** the rule preferentially calls large, activated, cycling, or genuinely intermediate/progenitor cells — the classic false positives — or removes more than ~2–3% of any class.

## Failure modes
- The expected doublet rate scales with loading concentration and therefore with protocol, so a fixed rate across sources is wrong by construction.
- The simulate-and-score method that the benchmarked tools use needs counts and cannot run on `pancreas_crosstech` at all.
- The smallest classes here cannot absorb *any* false-positive removals (`epsilon` 18, `mast` 25 on `pancreas_crosstech`; `CD34+` 14 on `pbmc_open_set`). A proxy hand-tuned until the metric moves is a hyperparameter search, not QC.
- The rule's reach is narrower than it looks: a "mutually exclusive lineage" test only addresses *cross-lineage* pairs, so on `pbmc_open_set` it can speak to a `CD19+ B` × `CD14+ Monocyte` mixture but says nothing about `CD8+ Cytotoxic T` versus `CD8+/CD45RA+ Naive Cytotoxic` — one lineage in two states, where a doublet and a genuine intermediate are the same vector. Same on `pbmc_crossprotocol` for `CD4+ T cell` versus `Cytotoxic T cell`.

## Evidence / sources
- Germain P-L, Lun A, Garcia Meixide C, Macnair W, Robinson MD 2021, *Doublet identification in single-cell sequencing data using scDblFinder*, **F1000Research** 10:979. https://doi.org/10.12688/f1000research.73600.2
- Xi NM & Li JJ 2021, *Benchmarking computational doublet-detection methods for single-cell RNA sequencing data*, **Cell Systems** 12(2):176–194. https://doi.org/10.1016/j.cels.2020.11.008
- Heumos L, et al. 2023, **Nature Reviews Genetics** 24:550–572. https://doi.org/10.1038/s41576-023-00586-w (doublet-detection chapter).
