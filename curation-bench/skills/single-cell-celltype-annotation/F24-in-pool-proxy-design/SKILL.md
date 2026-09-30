# Lever F24 — In-pool proxy design and its known biases

## One-line decision
Use this lever before spending an evaluation iteration on a question a training-pool experiment could answer — but design the proxy knowing that a proxy built inside one domain systematically understates the size of cross-domain effects and misranks options that are close together, so it is trustworthy for direction and for large qualitative differences and untrustworthy for anything near a plateau.

## Lever metadata
- **Group**: F — Budget & measurement economics
- **Strength**: Core
- **Acts on**: nothing in the artifact — it governs which questions cost an evaluation iteration and which are answered for free. Realized as a fit inside the training pool (cross-validation, leave-one-group-out, a held-out batch) using the frozen recipe.
- **Evidence quality**: That an internal split understates an external shift is a direct consequence of the two gaps being different sizes, and it is measurable rather than assumed. The *size* of the understatement is dataset-specific; treat any number quoted for one dataset as a fact about that dataset, not a constant.

## What the agent does
Builds a scoring loop entirely inside the training pool — stratified folds, or better, leave-one-group-out on whatever provenance axis varies (`batch`, `protocol`, `study`) — and uses it to screen candidate curation rules before committing an evaluation iteration to any of them. Crucially, it also **calibrates the proxy once**: take two or three settings whose real scores are already known from completed iterations, score them under the proxy, and record how the proxy's spread compares to the real spread. That single calibration converts the proxy from an oracle into an instrument with a known bias.

## The biology, explained
Held-out groups inside a training pool differ from one another by the amount that separate batches or lanes of one study differ — usually a modest technical offset. The evaluation domain differs from the whole training pool by the amount that separate technologies, chemistries, or laboratories differ — usually a much larger offset, because the capture chemistry itself changes which transcripts are detected at all. The proxy therefore measures a smaller version of the same kind of gap. That is exactly why it is informative about *direction* — the mechanism that helps across a small gap usually helps across a large one — and exactly why it cannot be trusted about *size*.

## Why it improves the training data / prediction
Evaluation iterations are the scarcest resource in the run, and most candidate rules are not worth one. A proxy that screens ten candidates for free and forwards two is worth several iterations by itself. The calibration step is what makes it safe: without it, agents repeatedly discover the same lesson the expensive way — a proxy difference of a fraction of a percent is taken as a ranking, an iteration is spent, and the result is flat or reversed. With it, a proxy difference can be compared against the proxy's own known compression factor, and small proxy differences can be discarded without spending anything. The proxy also answers questions the evaluation never can, because it can be run at many settings: learning curves (§F22), confusion structure (§F23), and score-vs-depth checks all live here.

## Use when
- Before any parameter-like decision, so that the sweep happens for free rather than on the evaluation set.
- When several candidate mechanisms are plausible and only one iteration is available.
- To answer structural questions — is this class internally separable, does this score correlate with depth, which pair carries the error — that do not need the real evaluation at all.

## Do not use when / cautions
- **Never rank near-tied options by the proxy.** This is the failure that recurs; the proxy's resolution is worse than its apparent precision, and a small proxy edge does not survive.
- The proxy's grouping axis must match the *kind* of shift the evaluation applies. Splitting by batch when the real shift is by technology measures the wrong invariance and can rate a technology-specific rule as excellent.
- A proxy is not free of the frozen recipe's quirks: use the same model, the same feature handling, and the same budget structure, or it is measuring a different problem.
- If a class is near the support floor, folding it further makes its proxy score meaningless — the proxy fails first exactly on the classes that matter most.
- Proxy results are evidence about the proxy. Record them as such, and never let a proxy result alone close a direction.

## Procedure
1. Choose the grouping axis that most resembles the evaluation's shift; state why.
2. Reproduce the frozen recipe exactly, including the budget and the floor.
3. **Calibrate once** against settings whose real scores are known: report the proxy spread and the real spread for the same pair of settings, and derive a rough compression factor.
4. Screen candidates; forward only those whose proxy difference is large relative to that factor. Log what was screened out, so a later iteration knows the space was searched rather than ignored.

## Validation checks
- The calibration pair and the resulting compression factor are recorded in the calibration file, not just used once and forgotten.
- The proxy's own variability is measured — rerun one setting under a different fold seed and report the spread — before any proxy difference is believed.
- Per-class proxy scores are inspected for classes near the floor, whose proxy values should be marked unusable rather than used.

## Failure modes
- **Near-tie ranking**: a fraction-of-a-percent proxy edge drives an iteration that lands flat or reversed.
- **Wrong axis**: the proxy's shift is not the evaluation's shift, so the screen is systematically miscalibrated in an unknown direction.
- **Recipe drift**: the proxy uses a slightly different model or feature handling and answers a different question.
- **Direction closed on proxy evidence**: a mechanism is abandoned because the proxy disliked it, when the proxy compresses exactly the effects that mechanism produces.

## Evidence / sources
- Ben-David S, et al. 2010, *A theory of learning from different domains*, **Machine Learning** 79:151–175. (the size of the domain gap governs the size of the error term; a smaller gap gives a smaller signal)
- Sugiyama M, Krauledat M, Müller K-R 2007, *Covariate Shift Adaptation by Importance Weighted Cross Validation*, **JMLR** 8:985–1005. (why ordinary cross-validation is biased when the test distribution differs)
- Varma S & Simon R 2006, *Bias in error estimation when using cross-validation for model selection*, **BMC Bioinformatics** 7:91. (selecting on a resampling estimate is itself a source of optimism)
- Cawley GC & Talbot NLC 2010, *On over-fitting in model selection and subsequent selection bias in performance evaluation*, **JMLR** 11:2079–2107. (repeated selection on the same internal estimate)
- Luecken MD, et al. 2022, *Benchmarking atlas-level data integration in single-cell genomics*, **Nature Methods** 19:41–50. (batch-level vs technology-level differences are not the same magnitude of shift)
