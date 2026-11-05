# Lever E21 — Scoring geometry and score stability

## One-line decision
Use this lever when a cell-scoring rule from this group has already been tried and the result was flat or ambiguous — the score's *representation* (which space, which metric, which normalisation) and its *stability* (how much it moves under resampling) are usually larger open questions than the scoring rule itself, and changing them is a different probe, not a parameter tweak.

## Lever metadata
- **Group**: E — Model-based cell scoring
- **Strength**: Established
- **Acts on**: nothing on its own — it modifies how any of §E17–§E20 is computed. Realized as **selection of training rows**, through whichever lever it is applied to.
- **Evidence quality**: That distance- and posterior-based rankings depend strongly on representation is not in doubt — it is the reason dimensionality reduction is standard practice in this field and the reason cosine and Euclidean disagree on high-dimensional sparse count data. That bagging a noisy ranking improves the resulting selection is standard variance-reduction reasoning. Neither is specific to annotation curation, and the size of the effect on a given task is not predictable.

## What the agent does
Takes an existing scoring lever and varies one of the things the score rests on, holding the lever's logic fixed. The axes worth separating:
- **Space** — raw gene axis, the canonical HVG panel, a PCA projection at some rank, or a supervised projection. Distances and centroids in a 2,000-dimensional sparse space are dominated by the few high-abundance genes; a low-rank projection removes per-gene noise dimensions before any geometry is computed.
- **Metric** — Euclidean vs cosine. Euclidean distance on `log1p(CP10k)` still carries residual depth; cosine removes vector length and so removes most of it.
- **Normalisation** — per-gene standardisation before distances changes which genes drive the geometry, usually promoting low-abundance genes and demoting the hormone/housekeeping bulk.
- **Estimator robustness** — a class centroid computed as a mean is dragged by outliers; a per-gene median or a trimmed mean is not. A centroid recomputed once from the cells nearest the first centroid is a cheap self-refinement.
- **Stability** — any score fitted on a resample is itself a random variable. Averaging the score over repeated folds, bags, or subsamples (rather than taking a single fit) denoises the *ranking*, which is what the selection consumes.

## The mechanism, explained
Every lever in this group reduces to "rank the cells by some scalar, then cut". The scalar is not the lever's idea — it is the idea *plus* a representation *plus* an estimator, and the last two carry as much of the answer as the first. Two selections that both call themselves "prototype selection" can share no cells at all if one ranks by Euclidean distance to a mean in the raw HVG space and the other by cosine distance to a per-gene median in a low-rank projection. A flat result therefore does not falsify the idea; it falsifies one instantiation of it, and the instantiation space is where much of the available variation lives.

## Why it improves the training data / prediction
Changing the space or the estimator changes *which cells are kept*, often substantially, at no extra evaluation cost and with no change to the composition. Because the composition is held fixed, a probe on this axis is unusually clean: any movement is attributable to the selection geometry alone. Bagging adds a second kind of gain — a single-fit ranking near the middle of the distribution is largely noise, and selection cuts often fall exactly there, so a denoised ranking changes the kept set most where it was least justified. **Evidence strength: the dependence is certain, the direction is not.** There is no prior that says cosine beats Euclidean or that rank-50 beats rank-100 on a given dataset; this lever is a way of searching a space that would otherwise be searched by accident.

## Use when
- A scoring lever has produced a flat or near-flat result and you are about to abandon the idea.
- A scoring lever has just won and you want to know how far it goes — the instantiation is usually the open part.
- The geometry is suspect: distances that correlate strongly with `ncounts`/`ngenes` are measuring the assay.

## Do not use when / cautions
- **Do not treat this as a parameter sweep.** A projection rank or a metric changes what the score *means*; if the one-line statement of the mechanism changes, it is a different mechanism and should be ranked as one.
- Once the movements across instantiations are all small relative to what an equivalent re-draw of the data produces, the axis is exhausted; continuing is measuring nothing.
- A supervised projection (LDA and relatives) fitted on the training labels makes the geometry label-derived. That is legitimate for selecting *cells* and forbidden for the gene mask.
- Bagging costs compute inside the training pool, not evaluation iterations — but a bagged score fitted on tiny classes is still unstable, and averaging noise yields smoother noise.

## Procedure
1. Fix the scoring lever and the composition; change exactly one of space / metric / normalisation / estimator / bagging.
2. Before trusting any geometry, check the correlation between the score and `ncounts`/`ngenes`. A strong correlation means the assay is driving it.
3. Record the full instantiation with the result — "prototype selection" without the space and metric is not a reproducible description.
4. When bagging, report the number of bags and the rank correlation between a single-fit and the bagged ranking; if they agree closely, the bagging bought nothing and the compute is better spent elsewhere.

## Validation checks
- The kept set actually changed: report the overlap with the previous incumbent's kept set. A geometry change that keeps 98% of the same cells has not been tested.
- Score-vs-depth correlation reported.
- Per-class counts unchanged from the incumbent composition, so the probe is clean.

## Failure modes
- **Depth in disguise**: the geometry ranks by library size and the "selection" is a depth filter.
- **Untestable change**: the new instantiation selects nearly the same cells, and a flat result is read as "the idea does not work".
- **Drift into a new mechanism**: enough of the instantiation changes at once that the result cannot be attributed, and the lesson is lost.
- **Smoothed noise**: bagging a score that is noise produces a stable ranking of nothing, which is more convincing and equally uninformative.

## Evidence / sources
- Breiman L 1996, *Bagging predictors*, **Machine Learning** 24:123–140. (variance reduction by averaging over resamples)
- Aggarwal CC, Hinneburg A, Keim DA 2001, *On the Surprising Behavior of Distance Metrics in High Dimensional Space*, **ICDT**. (why Euclidean distance degrades and why the metric choice is not cosmetic)
- Kobak D & Berens P 2019, *The art of using t-SNE for single-cell transcriptomics*, **Nature Communications** 10:5416. (representation choices dominate what the geometry shows in this data)
- Luecken MD & Theis FJ 2019, *Current best practices in single-cell RNA-seq analysis: a tutorial*, **Molecular Systems Biology** 15:e8746. (PCA rank and normalisation as standard, consequential choices)
- Rousseeuw PJ & Leroy AM 1987, *Robust Regression and Outlier Detection*, Wiley. (median/trimmed estimators of location vs the mean)
