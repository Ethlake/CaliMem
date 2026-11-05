# Lever 5 — Cell-type / line / donor composition
## One-line decision
Use this lever when the held-out target context (a cell line / type / donor) differs from your training mix and the current mix does not transfer. Treat lightly / avoid when the dataset is single-context (no cross-line axis to compose), where transfer must instead live on the perturbation axis.

## Lever metadata
- **Group**: B — Covariate-axis composition
- **Strength**: Core
- **Acts on**: `obs` cell-line / cell-state context field (`cell_line`; in Jiang24 cross-referenced with `Batch_info`)
- **Evidence quality**: demonstrated-for-perturbation-prediction

## What the agent does
From the available biological contexts (cell lines, primary cell types, or human donors), choose which to keep in TRAIN and which is the held-out target, plus the mixing ratio among training contexts. Concretely, the decision is:
- **Which to hold out**: reserve one context as the target prediction context; everything else is candidate TRAIN.
- **Which to keep**: include all-but-one context's `(perturbation, context)` cells in training, *or* a chosen subset.
- **Mixing ratio**: weight/subsample the retained training contexts so the training distribution best covers (resembles) the held-out one.

The context label is an `obs` categorical. Because the eval is a covariate-transfer split (train on some contexts → predict an unseen context), this choice *defines* the generalization the model is asked to perform — no later curation step can compensate for getting it wrong.

## The biology, explained
- *Cell line*: an immortalized population from one source (often a tumor) that divides indefinitely — e.g. K562 (chronic-myeloid-leukemia), A549 (lung adenocarcinoma), MCF7 (breast cancer). Each has a distinct baseline transcriptome and wiring, so the *same* perturbation can produce different downstream effects in different lines.
- *Cell type*: a functional identity (T cell, melanocyte); a "line" is one cultured instance of a type.
- *Donor*: the individual a primary (non-immortalized) sample came from; donor-to-donor genetic/state differences are a covariate just like cell line.
- *Perturb-seq*: a pooled CRISPR screen read out by scRNA-seq, so every cell carries a perturbation label + full expression profile.
- *CRISPRi* (interference) silences/knocks-down a gene's expression; *CRISPRa* (activation) up-regulates it.
- *KO* = knockout (loss of gene function); *TF-KO* = knocking down a transcription factor (a protein that controls other genes' expression).
- *Why context matters here*: each line has distinct baseline mRNA levels and distinct regulatory wiring, so the *same* genetic perturbation can produce different downstream effects in different lines — this is the entire reason cross-line transfer is non-trivial.

## Why it improves the training data / prediction
A model can only learn a context's response map if two conditions hold:
- (a) that context's **baseline** state is represented in training, and
- (b) the **direction** in which perturbations move cells is observed in nearby contexts.

Including contexts whose baseline and response geometry resemble the target lets the model *interpolate* rather than *extrapolate*; including dissimilar contexts can inject conflicting (perturbation→effect) signal and actively *hurt* transfer.

STATE's central empirical finding is exactly this context-dependence: training across many contexts (70 perturbation contexts / 100M+ perturbed cells) with context-aware transitions improved discrimination of true perturbation effects by **>50%** over context-agnostic baselines, and naive models often fail to beat a "predict the dataset mean shift" baseline when the target context is unseen.

*Evidence strength: demonstrated for perturbation prediction.* scPerturBench (27 methods, 29 datasets) shows cross-context generalization is the regime where most methods, **including foundation models**, degrade most — so training-context composition is a first-order driver of measured accuracy, not merely QC. **Honest caveat**: "pick the most similar contexts" is a heuristic; the benchmarks document *that* context choice matters more than they prescribe an optimal selection rule.

## Use when
- The eval is a held-out cell-line / type / donor (covariate transfer) and your TRAIN mix doesn't cover it.
- Multiple biological contexts are available (McFaline23: 3 lines; Jiang24: 6 lines).
- You can estimate baseline/response similarity between candidate train contexts and the target.
## Do not use when / cautions
- The dataset is single-context (Norman19, Frangieh21) — no cross-line axis; do not fabricate one.
- You would add a dissimilar context indiscriminately — it can degrade transfer rather than help.
- Never move the target context (or any of its cells) into TRAIN; that leaks the eval.


## Applies to (per dataset)
- **Norman19 (CRISPRa · combination · K562)**: limited — single line (K562), context effectively fixed; this dataset's transfer lives on the perturbation axis, not the covariate axis.
- **Frangieh21 (Cas9 KO · covariate_transfer)**: limited — 1 melanocyte-derived melanoma line, no cross-line axis; its covariate transfer is on the treatment axis (lever 6).
- **McFaline23 (CRISPRi · covariate_transfer · no mito)**: yes — 3 GBM (glioblastoma) lines are the context axis; cross-line transfer of the 529 KOs is a valid split.
- **Jiang24 (CRISPRi · covariate_transfer · mixscale_score)**: yes — 6 cell lines (context field, cross-referenced with `Batch_info`); the richest line axis here.

## Procedure
1. On the TRAIN split only, read the context `obs` field; list available contexts and their cell counts.
2. Identify the held-out target context fixed by the eval; never let its cells enter TRAIN.
3. Estimate similarity (baseline transcriptome / response geometry) between each candidate train context and the target.
4. Keep contexts that cover the target's baseline and response direction; optionally weight/subsample so the TRAIN mix best matches the target.
5. Drop or down-weight contexts that inject conflicting (perturbation→effect) signal.

## Validation checks
- Always read `cosine_logfc` together with `rank_rmse` (high fit + rank ≈ 0.5 = mode collapse).
- Compare transfer accuracy with vs without a candidate context in TRAIN; keep only if it helps the held-out context.
- Sanity-check that no target-context cells leaked into TRAIN.

## Failure modes
- Adding dissimilar contexts injects conflicting signal and *hurts* transfer.
- "Most similar context" is a heuristic, not a proven optimal rule — over-trusting it can mislead.
- Single-context datasets offer no lever here; forcing a split mislabels perturbation-axis transfer as covariate transfer.

## Evidence / sources
- Adduri et al. 2025, *Predicting cellular responses to perturbation across diverse contexts with State*, bioRxiv. https://doi.org/10.1101/2025.06.26.661135 — context-aware transition model; >50% improvement claim.
- Wu, Liu, Yang et al. 2025, *Benchmarking algorithms for generalizable single-cell perturbation response prediction*, Nature Methods (scPerturBench). https://doi.org/10.1038/s41592-025-02980-0 — cross-context generalization as the hard regime; repo https://github.com/bm2-lab/scPerturBench.
