# Lever B6 — Protocol & platform composition
## One-line decision
Use this lever when training spans more than one chemistry (decide whether to keep both, weight toward the one nearer the query regime, or drop one), or when you need to characterize — rather than fix — a one-directional protocol gap; the real training-side choice exists **only on `pbmc_crossprotocol`**, elsewhere the lever's output is a *diagnosis* that routes effort to the gene-mask axis and §D16.

## Lever metadata
- **Group**: B — Domain / source composition
- **Strength**: Core
- **Acts on**: `obs['protocol']`, `obs['batch']`, per-source medians of `obs['ncounts']`/`obs['ngenes']`, and the split map in `uns['schema']` (metadata, not evaluation expression — reading it is legal); `protocol_split_map` is authoritative on `pbmc_crossprotocol`
- **Evidence quality**: Core — the protocol effect is demonstrated and quantified (Ding et al. 2020; Mereu et al. 2020 independently); the composition/mixing rule is a heuristic with no established optimal ratio and must be measured on validation

## What the agent does
Chooses which sequencing **protocols/chemistries** form the reference, and in what proportion, given the (fixed) protocols the query will come from. A **protocol** here is the library-preparation chemistry: droplet 3′-tagged methods (10x, Drop-seq, Seq-Well, inDrop/inDrops) are shallow and molecule-counted; plate/full-length methods (SMART-Seq2, SMARTer, Fluidigm C1, CEL-Seq/CEL-Seq2) are far deeper and read-derived. Where training spans more than one chemistry, the decision is whether to keep both, weight toward the one more similar to the query domain, or drop one. Where training is a single chemistry, the decision degenerates to *acknowledging* the gap and routing effort to the levers that narrow it (the gene-mask axis cross-source support, §D16 depth harmonization) — the lever's output there is the *diagnosis*.

## The biology, explained
Protocol differences are not noise around a common mean; they change *which molecules are observed*. **3′-tagged UMI protocols** (10x, Drop-seq, Seq-Well, inDrops, CEL-Seq2) count molecules at the transcript's 3′ end and are shallow; **full-length protocols** (SMART-Seq2, SMARTer, Fluidigm C1) read across the transcript body, are far deeper, detect more genes per cell, and produce read-derived (not molecule-derived) values. Consequences that matter for a classifier: gene-length bias exists in full-length data and not in UMI data; the *set* of detectable genes differs (low-expression transcription factors surface in deep data and vanish in shallow data); and cell-type recovery itself differs, because fragile or low-RNA populations survive some protocols and not others. Ding et al. measured all of this directly on matched PBMC samples across seven methods and found systematic, method-specific differences in sensitivity and in which populations were resolved.

## Why it improves the training data / prediction
The classifier's decision function is fitted in the reference chemistry's coordinate system. If the query chemistry detects a third as many genes per cell, the query points are systematically shrunk toward the origin in `log1p(CP10k)` space, and a linear boundary fitted on the reference cuts through them in the wrong place; if the query chemistry is *deeper*, the query points are inflated. Composing the reference so it contains, or at least brackets, the query's depth regime reduces this. Where the reference contains multiple chemistries, keeping both forces the model toward features that are stable across chemistries — an implicit invariance constraint — at the cost of fitting neither chemistry optimally. **Evidence strength: the protocol effect is demonstrated and quantified (Ding et al. 2020; Mereu et al. 2020 independently); the composition rule is a heuristic.** Abdelaal demonstrated that cross-platform annotation is the regime where methods degrade, which establishes that this axis dominates the score. What no source establishes is an optimal mixing ratio — measure it on validation, and note that on `pbmc_crossprotocol` the validation protocol (inDrops) and the test protocols (Drop-seq, Seq-Well) sit at *different* depths, so a composition tuned to validation can be mis-tuned for test.

## Use when
- Training spans more than one chemistry, or you need to characterize (rather than fix) a one-directional protocol gap.

## Do not use when / cautions
- The real training-side choice exists **only on `pbmc_crossprotocol`** (v2: 5,435 cells, median 505 genes; v3: 2,730 cells, median 810). On `pancreas_crosstech` training is a single chemistry and the *shallowest* in the file (inDrop, median 1,702–2,076 genes per batch) while every evaluation technology is deeper (up to `fluidigmc1` at 7,053) — there is nothing to compose. On `pbmc_open_set` the lever is inert in both directions: train and query are the same 10x Chromium run of one study, so there is no protocol gap to weight toward and nothing for the diagnosis to route.
- **Revert if:** the composition tuned on validation moves test in the opposite direction — a live risk on `pbmc_crossprotocol`, where the validation protocol (`inDrops`, median 184 genes) and the test protocols (`Drop-seq` 388, `Seq-Well` 330) sit at different depths.


## Applies to (per dataset)
- **`pancreas_crosstech`** — training is a single chemistry (`obs['protocol'] == 'inDrop'`, the *shallowest* in the file) and the evaluation domains span CEL-Seq, CEL-Seq2, Fluidigm C1, SMART-Seq2, and SMARTer, up to two orders of magnitude deeper. There is no composition choice; the lever's output here is the diagnosis that the domain gap is one-directional and large, which is what motivates §C11 and §D16 on this dataset.
- **`pbmc_crossprotocol`** — the canonical instance and the only one with a real training-side protocol choice. `obs['protocol']` ∈ {`10x Chromium v2` (train, 5,435 cells, median 1,878 counts / 505 genes), `10x Chromium v3` (train, 2,730, median 3,813 / 810), `inDrops` (val, 3,020, median 289 / 184), `Drop-seq` (test, 2,813, median 844 / 388), `Seq-Well` (test, 2,979, median 643 / 330)}. The training pair is the *deepest* pair and both evaluation domains are shallower — v2 is much closer to the query regime than v3. Weighting toward v2, or downsampling v3 (§D16), is the concrete instantiation. `uns['schema']['protocol_split_map']` is authoritative.
- **`pbmc_open_set`** — single protocol (`10x Chromium`) on both sides of a within-group split; there is no protocol gap at all, which is what makes it the clean control *within* the scored set: a curation whose benefit is really a protocol-adaptation effect should do nothing here, and if it does something here the effect is coming from somewhere else.

## Procedure
1. Where training spans two chemistries, decide whether to keep both, weight toward the one nearer the query regime, or drop one, using `obs['protocol']` and per-source medians of `obs['ncounts']`/`obs['ngenes']`.
2. On `pbmc_crossprotocol` the concrete move is weighting toward v2 (nearer the query depth) or downsampling v3 (§D16); consult `uns['schema']['protocol_split_map']`.
3. Where training spans one chemistry, the lever's output is the *diagnosis* that routes effort to the gene-mask axis and §D16 — record it, do not force a composition change.

## Validation checks
- **Keep if:** `by_group` macro F1 improves on the evaluation protocols and the confusion matrix stops showing a class recovered only where the query chemistry resembles its dominant training chemistry.
- **Revert if:** the composition tuned on validation moves test in the opposite direction — a live risk on `pbmc_crossprotocol`, where the validation protocol (`inDrops`, median 184 genes) and the test protocols (`Drop-seq` 388, `Seq-Well` 330) sit at different depths.

## Failure modes
- The real training-side choice exists **only on `pbmc_crossprotocol`** (v2: 5,435 cells, median 505 genes; v3: 2,730 cells, median 810). On `pancreas_crosstech` training is a single chemistry and the *shallowest* in the file (inDrop, median 1,702–2,076 genes per batch) while every evaluation technology is deeper (up to `fluidigmc1` at 7,053) — there is nothing to compose. On `pbmc_open_set` the lever is inert in both directions: train and query are the same 10x Chromium run of one study, so there is no protocol gap to weight toward and nothing for the diagnosis to route.

## Evidence / sources
- Ding J, Adiconis X, Simmons SK, et al. 2020, *Systematic comparison of single-cell and single-nucleus RNA-sequencing methods*, **Nature Biotechnology** 38:737–746. https://doi.org/10.1038/s41587-020-0465-8 (seven methods on matched samples; the source of `pbmc_crossprotocol`).
- Mereu E, Lafzi A, Moutinho C, et al. 2020, *Benchmarking single-cell RNA-sequencing protocols for cell atlas projects*, **Nature Biotechnology** 38:747–755. https://doi.org/10.1038/s41587-020-0469-4 (independent protocol benchmark; **note**: this is *not* the Ding paper — the two are adjacent articles in the same issue and are frequently mis-cited for each other).
- Abdelaal T, et al. 2019, **Genome Biology** 20:194. https://doi.org/10.1186/s13059-019-1795-z
