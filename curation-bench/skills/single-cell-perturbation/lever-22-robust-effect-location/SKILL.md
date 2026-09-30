# Lever 22 — Robust location estimation for the effect
## One-line decision
Use this lever when a perturbed group is a *mixture* rather than a population — responders, non-responders, partially edited cells, doublets — because the group mean is then an estimate of no one's biology, and the standard fixes (trimming, a robust location estimator, or re-estimating after removing the obvious non-responders) change the label itself, not just which cells you keep.

## Lever metadata
- **Group**: F — Reference & estimator
- **Strength**: Established
- **Acts on**: which cells within a perturbation group contribute to that group's aggregate — realized as cell selection within the group. Distinct from lever 14, which asks *which cells are escapers*; this asks *what estimator to use given that some are*, and in particular how to avoid estimating the effect with the very cells you are trying to exclude.
- **Evidence quality**: Robust location estimation is classical and well characterised, including the specific failure this lever addresses (the masking effect, where a non-robust initial estimate is dragged by the contaminants and therefore fails to flag them). Its application to perturbation labels is a direct transfer of that theory; the size of the gain on a prediction metric is not established.

## What the agent does
Stops treating a perturbation's profile as "the mean of the cells carrying that guide" and treats it as a location estimate of a contaminated distribution. Options in increasing strength: (a) a **trimmed or median** location instead of the mean; (b) an **explicit two-pass estimate** — form a rough effect direction from all cells, use it to score and drop the cells that do not move along it, then **recompute the direction from the retained cells only** and, if needed, re-score; (c) a **mixture-aware** estimate that models responders and non-responders as two components rather than thresholding on one score.

## The biology, explained
A perturbation is delivered, not achieved. A guide can be present in a cell that was never edited, edited in-frame, or that compensates through a paralogue; a drug can reach a cell in a refractory state. What is labelled "perturbed" is therefore a mixture of cells that responded and cells that did not, and the fraction that did not can be large — in some screens the majority. The unresponsive cells are, by construction, near the control state, so the group mean is a weighted average of the true perturbed state and the control state, pulled toward control in proportion to the escaper fraction. The effect is attenuated but its *direction* also rotates, because escapers are not distributed symmetrically around the responders.

## Why it improves the training data / prediction
Attenuation matters less than it looks under a direction metric, but rotation matters directly: the label the model is trained on points somewhere between the true effect and no effect at all. Removing escapers repairs this — but the standard way of finding them is circular. **The score used to identify escapers is usually a projection onto the effect direction, and that direction was computed from all cells, escapers included.** Contamination therefore blunts the very instrument used to detect it, and worst exactly where the effect is weak and the repair matters most. Estimating the direction a second time, from the cells that survived the first pass, breaks the circle. **Evidence strength: the masking effect and its two-pass remedy are classical; the specific benefit here is a transfer of that argument, and it must be measured.**

## Use when
- The perturbation is a CRISPR knockout/knockdown or any intervention with known incomplete penetrance.
- A perturbed group's cells sit in two clusters, one of which overlaps the control distribution.
- Escaper removal (lever 14) has been applied and the gain was smaller than the escaper fraction suggests it should be — a signature of a contaminated detection direction.

## Do not use when / cautions
- **Iterative trimming converges to the core.** Each pass removes the cells least like the current estimate, so repeated passes shrink the retained set toward a tight mode and understate the effect's true spread. Two passes is a repair; five is a different estimator with a much smaller effective sample.
- A group whose "escapers" are actually a second real biological response has just had one of its two responses deleted. The mixture argument does not distinguish a non-responder from a heterogeneous responder.
- Trimming reduces the cell count backing the estimate, so it interacts directly with minimum support (lever 10); a group near the floor cannot afford it.
- Say which estimator produced the label. "Mean after removing 10%" and "median" and "two-pass mean" are three different labels, and comparing runs that used different ones compares nothing.

## Procedure
1. Estimate the effect direction from all cells in the group (pass 1).
2. Score each cell along that direction; identify the cells with no movement.
3. **Recompute the direction from the retained cells only** (pass 2) and re-score. Report how much the direction moved between passes — if it barely moved, the contamination was mild and the extra pass was not needed; if it moved a lot, pass 1 was badly contaminated and the first ranking should not be trusted.
4. Record the retained fraction per group and check it against the group's support floor.

## Validation checks
- Direction change between pass 1 and pass 2 is reported per group, not just globally.
- Retained fraction per group tabulated; groups where the retained fraction is extreme in either direction are inspected individually.
- The trimmed estimate is compared to a plain median for the same group — large disagreement means the mixture is not well separated and the threshold is arbitrary.

## Failure modes
- **Masking**: only one pass is used, the contaminated direction fails to flag the contaminants, and the apparent cleaning does very little.
- **Over-trimming**: repeated passes contract the group to its mode, the effect's spread is lost, and downstream variance-based statistics are computed against a distribution that no longer exists.
- **Heterogeneity deleted**: a genuine second response state is removed as escapers.
- **Silent estimator change**: the label definition changes mid-run and earlier iterations are no longer comparable.

## Evidence / sources
- Rousseeuw PJ & Leroy AM 1987, *Robust Regression and Outlier Detection*, Wiley. (masking; why a non-robust initial fit fails to reveal the contaminants that biased it)
- Alfons A, Croux C, Gelper S 2013, *Sparse least trimmed squares regression*, **Annals of Applied Statistics** 7(1):226–248. (trimmed estimation and the cost of iterating it)
- Papalexi E, et al. 2021, *Characterizing the molecular regulation of inhibitory immune checkpoints with multimodal single-cell screens*, **Nature Genetics** 53:322–331. (mixscape: perturbation signature, then a mixture model separating perturbed from non-perturbed cells)
- Jiang L, et al. 2011, *Synthetic spike-in standards for RNA-seq experiments*, **Genome Research** 21:1543–1551. (measurement variability at low counts, the regime where the location estimate is least stable)
- Dixit A, et al. 2016, *Perturb-Seq: dissecting molecular circuits with scalable single-cell RNA profiling of pooled genetic screens*, **Cell** 167(7):1853–1866. (incomplete penetrance in pooled screens)
