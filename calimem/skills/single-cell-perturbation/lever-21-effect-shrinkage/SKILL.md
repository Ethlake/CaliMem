# Lever 21 — Shrinkage & variance moderation of the effect estimate
## One-line decision
Use this lever when the metric compares *directions* of log-fold-change vectors — a raw per-gene LFC has a variance that explodes at low counts, and a direction metric weights every coordinate equally, so the vector's direction is set disproportionately by its least reliable genes unless those genes are shrunk toward zero.

## Lever metadata
- **Group**: F — Reference & estimator
- **Strength**: Established
- **Acts on**: how the per-gene effect is estimated from the cells you kept — realized through the cells included and, where the harness permits, through the values you place in `X`. It changes the *estimator*, not which perturbations exist.
- **Evidence quality**: Empirical-Bayes moderation of per-gene effects is the standard, benchmarked practice in differential expression (limma, DESeq2) and its variance-reduction property is well established. What is *not* established is the size of the downstream gain on a perturbation-prediction metric, because the model refits on whatever labels you supply and may partly relearn the instability you removed.

## What the agent does
Recognises that an LFC vector is a vector of *estimates*, each with its own standard error, and that the naive estimate is the worst-behaved exactly where counts are lowest. Three families of response, in increasing strength: (a) **restrict the coordinate set** so that genes whose effect cannot be estimated do not enter the vector at all (this is lever 4's panel question, seen from the estimator's side); (b) **stabilise the transform** so per-gene variance is less count-dependent; (c) **moderate the estimate** — shrink each gene's effect toward zero by an amount that grows with its standard error, so that unreliable coordinates contribute little direction. Any of these is realised through which cells are aggregated and how the aggregate is formed.

## The biology, explained
Counts are the measurement, and a gene detected in a handful of cells has a fold change whose sampling distribution is enormously wide — a gene that goes from 1 count to 3 has a threefold "effect" that is indistinguishable from noise, while a gene that goes from 300 to 900 has the same fold change and is real. Transcript abundance in these data spans several orders of magnitude, so a single perturbation vector contains coordinates whose reliability differs by orders of magnitude too. Nothing in the raw LFC records that difference: the vector presents a wild estimate and a solid one as two numbers of equal standing.

## Why it improves the training data / prediction
A cosine or correlation metric normalises the vector's length but not its coordinates' reliability. Every low-count gene contributes a large, near-random component, and with thousands of such genes their aggregate can dominate the direction that the reliable genes were trying to express. Shrinkage removes that contribution in proportion to how untrustworthy it is, so the label the model is asked to reproduce is closer to the effect that actually happened. The same argument applies to the model's *training signal*, not only to evaluation: a model fitted on unmoderated labels spends capacity fitting noise coordinates. **Evidence strength: the estimator property is established; the prediction gain is inferred and must be measured.**

## Use when
- The target panel is broad and includes low-abundance genes.
- Effects are small relative to per-gene noise, so the direction is fragile.
- Per-perturbation cell counts are uneven, which makes coordinate reliability differ *between* targets as well as within one.

## Do not use when / cautions
- **Shrinkage is a bias–variance trade, and it can shrink the signal.** A perturbation whose true effect lives in a few low-abundance genes — a transcription-factor knockout hitting its own low-expressed regulon — is exactly the case where moderation removes the answer.
- Shrinking toward zero is not neutral under a direction metric: it moves the vector toward whichever coordinates were *not* shrunk. Know which genes you are implicitly promoting.
- Do not confuse a restriction of the panel with moderation of the estimate. Removing a gene sets its coordinate to zero for every target; moderating it leaves targets that have real evidence for that gene intact.
- If the harness computes the aggregation, the only handles you have are which cells enter it and, where allowed, the values in `X`. Say which one you used — the two have different failure modes.

## Procedure
1. Estimate, per gene, how reliable its effect can be given the cells backing each perturbation — detection rate and per-group count are enough for a first pass.
2. Choose one response (panel restriction, variance-stabilising transform, or explicit moderation) and apply it uniformly across targets; a per-target choice makes the label set internally inconsistent.
3. Report the correlation between per-gene shrinkage and per-gene abundance — it should be strong, and if it is not, the moderation is doing something you did not intend.
4. Check a handful of known-strong perturbations by eye: their top genes should survive.

## Validation checks
- The direction of a strong, well-supported perturbation is essentially unchanged; only the weak coordinates moved.
- The distribution of per-gene contribution to vector length before and after is reported.
- No target's vector became degenerate (nearly all coordinates shrunk to zero), which happens when a target's support is too thin for any coordinate to be trusted — that is lever 10's problem surfacing here.

## Failure modes
- **Signal shrinkage**: a genuinely low-abundance regulon is moderated away and the perturbations that act through it become unpredictable.
- **Implicit re-weighting**: shrinkage promotes the high-abundance genes, and the metric quietly becomes a measure of agreement on housekeeping-scale genes.
- **Inconsistent labels**: moderation applied with per-target parameters, so the target set no longer lives in one comparable space.
- **Double counting**: a panel restriction and a moderation applied together, each justified by the other's rationale, with the joint effect unexamined.

## Evidence / sources
- Smyth GK 2004, *Linear models and empirical Bayes methods for assessing differential expression in microarray experiments*, **Statistical Applications in Genetics and Molecular Biology** 3(1):Article 3. (moderated statistics; the canonical shrinkage argument)
- Love MI, Huber W, Anders S 2014, *Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2*, **Genome Biology** 15:550. (LFC shrinkage specifically, and why raw LFC is unusable at low counts)
- Stephens M 2017, *False discovery rates: a new deal*, **Biostatistics** 18(2):275–294. (adaptive shrinkage; shrinking by evidence rather than by a fixed rule)
- Law CW, Chen Y, Shi W, Smyth GK 2014, *voom: precision weights unlock linear model analysis tools for RNA-seq read counts*, **Genome Biology** 15:R29. (making per-observation reliability explicit)
- Squair JW, et al. 2021, *Confronting false discoveries in single-cell differential expression*, **Nature Communications** 12:5692. (what unmoderated single-cell DE produces)
