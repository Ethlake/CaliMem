# A Coreset Selection of Coreset Selection Literature: Introduction and Recent Advances

## One-line decision
Use this skill to name the family a selection move belongs to before you build it, so you inherit that family's documented cost and characteristic failure instead of rediscovering both. Avoid it when you need something implementable: it specifies no method of its own, it points at the papers that do.

## Skill metadata
- **Skill type**: method-taxonomy-and-triage
- **Paper kind**: survey
- **Actionability**: medium
- **Evidence quality**: full_paper

## Goal
Place a candidate subset-selection move into the field's taxonomy — training-free, training-oriented, or label-free, and within those the specific family — so that a selection budget buys a mechanism not yet tried rather than a renamed one.

## Problem signature
- Modality: the formalism is image classification over labelled `(x, y)` pairs, and the survey states plainly that its comparable evidence is concentrated there.
- Data state: a fully labelled pool. Neighbouring paradigms are separated in the survey's paradigm table by what supervision exists at selection time: active learning queries labels, label-free selection has none, distillation emits synthetic rows instead of a subset.
- Scale regime: CIFAR-scale benchmarks for the controlled comparisons, up to trillion-token pretraining corpora in the applications section.
- Model requirement: none for training-free families; a partially trained model for every training-oriented family; a pretrained encoder for embedding-space and label-free families.

## Use when
- You are about to spend a selection iteration and want to check whether the mechanism is new to your run log.
- You have a method name from another card and need to know what signal it consumes before costing it.
- Your pruning ratio changed and you want the field's expectation for which family wins at the new ratio.

## Do not use when
- You need a procedure precise enough to implement. Each family gets roughly a page and the primary papers are cited.
- You need cross-method numbers you can trust outside standardized image benchmarks. The survey says comparisons at web scale are entangled with quality filtering rather than subset selection.
- Your problem is dataset distillation. That row of the paradigm table produces a synthetic set, not a subset of real rows, and the survey keeps it separate deliberately.

## Required inputs
- **candidate_move**: your intended selection written as a triple — what signal is computed per row, what rule ranks or optimizes over it, what model state produces the signal.
- **pruning_ratio**: the fraction discarded. The survey's family recommendations are stated as a function of it, so a family verdict without it is unusable.

## Optional inputs
- **run_log**: families already spent, so that a repeat becomes visible.
- **embedding**: the encoder, if the move lives in feature space. The survey treats the encoder as the main free variable of training-free selection.
- **validation_split**: relevant only if the move turns out to be bilevel.

## Outputs
- **family_label**: random, geometry/coverage, embedding-space, scoring, decision-boundary, submodular, gradient-matching, bilevel, or label-free.
- **cost_expectation**: the family's position in the survey's single-GPU timing comparison of selection plus training.
- **known_failure**: the family's characteristic failure, now expected rather than discovered.

## Assumptions and prerequisites
- Almost every method surveyed was developed and tuned under an implicit clean-data assumption; the survey names this and calls outlier filtering robustness-critical rather than optional.
- Coverage is defined geometrically: the probability mass of the data distribution falling inside radius-`r` balls around the selected points. Any coverage claim presumes a metric and a radius you have chosen.
- Submodular and coverage objectives are NP-hard exactly; every practical result rests on the greedy `1 - 1/e` guarantee, roughly 63% of optimal.
- Selection cost is part of the budget. A family that pays for itself at one pruning ratio may not at another.

## Procedure
1. **Rewrite the move as a triple**
   Action: State it as (signal per row, selection rule, model state that produced the signal). Example: (per-sample gradient norm at epoch t, take top-k, partially trained target model).
   Why: The survey's split is driven by what signal is available, not by what the method is called; two differently named methods with the same triple are the same move.
   Note: If you cannot name the model state, the move is training-free whether you meant it to be or not — and then the encoder, not the rule, is the thing you are actually choosing.
2. **Split on supervision and training signal**
   Action: Assign to training-free (geometric or statistical properties of the inputs alone), training-oriented (loss, gradients, margins, forgetting events from actual training), or label-free (no ground-truth labels at selection time).
   Why: This is the survey's top-level cut and it determines cost more than any later choice.
   Note: Label-free is not a fourth kind of signal; it is training-free or training-oriented with pseudo-labels or representation proxies substituted for labels, which is why its failures are the substitute's failures.
3. **Within training-free, name it**
   Action: Random (uniform, zero overhead, unbiased by class or difficulty); Herding (greedily match the coreset's feature mean to the dataset's, a moment constraint); k-Center Greedy (minimize the maximum distance from any unselected point to its nearest selected point, a minimax facility-location problem); or either of the latter two run in a foundation-model embedding space.
   Why: These differ in what they preserve — global statistics for Herding, worst-case coverage for k-Center — not in cost class.
   Note: Random is not a strawman. The survey keeps it as the reference baseline because redundancy in large pools means a random subset already covers much of the distribution; it degrades mainly at high pruning ratios.
4. **Within training-oriented, pick one of five families**
   Action: Scoring-based (forgetting counts, GraNd gradient norms with the cheaper EL2N error-norm approximation, sensitivity as a worst-case relative loss contribution turned into a sampling probability); decision-boundary (DeepFool's smallest adversarial perturbation, contrastive active learning's close-in-features-but-divergent-in-prediction pairs); submodular (facility location for coverage, graph cut for redundancy, greedily maximized; FASS filters to an uncertain candidate pool first, PRISM and SIMILAR generalize to conditional gain and submodular mutual information against a query and a conditioning set); gradient-matching; or bilevel.
   Why: All five consume training signal, but they optimize different things, and the survey's practical guidance differs per family.
   Note: Scoring families rank rows in isolation; submodular and gradient-matching families score a set. That is the distinction that decides whether your rule can be a sort or has to be a greedy loop.
5. **Separate gradient-matching from bilevel by the target**
   Action: Gradient-matching asks whether the weighted subset reproduces the full training gradient (CRAIG bounds the worst-case gap and recasts it as facility location; GradMatch minimizes a regularized squared reconstruction error with orthogonal matching pursuit). Bilevel asks whether training on the subset reduces a held-out loss (GLISTER on a validation set, RETRIEVE on a labelled set in the semi-supervised case).
   Why: The survey is explicit that these look similar and are not: gradient-matching approximates the training update direction and needs no held-out signal, so any generalization gain is indirect.
   Note: Bilevel needs a validation split or a labelled proxy and hypergradient-style approximations. It buys robustness to redundancy and a handle on shift or noise, and pays with sensitivity to how that split was built.
6. **Check the family against your pruning ratio**
   Action: At aggressive pruning, prefer coverage-oriented and submodular objectives; at moderate pruning, training-oriented scoring targets model-specific utility better.
   Why: The survey's summary and its CIFAR-10 comparison agree that no family wins across the range — the leaders swap over as the retained fraction changes.
   Note: The direction of the difficulty axis flips with pool size. The survey reports the finding it builds on: keep easy, high-margin rows when the pool is small, keep hard, low-margin rows when it is large, and prune harder as the pool grows. Its own CIFAR-10 curves put the take-over near 10% retained.
7. **Check the clean-data assumption before committing**
   Action: If label noise or outliers are plausible, filter for them first, or choose coverage over hardness.
   Why: Hardest-first criteria become outlier-dominated under corruption, because a mislabelled row looks exactly like a maximally informative one.
   Note: The survey treats this as the standing weakness of the whole field, not a caveat on one family. It also notes a second-order effect: skewed weighting shrinks the effective sample size below the subset size, so a large model can overfit a subset that looks big enough.

## Parameters to set
- **pruning_ratio** — Role: the fraction discarded, which the survey treats as the main regime variable. How to set: fix it from your compute budget first, then choose the family, not the other way round. Default/range: the survey's comparisons span roughly 1% to 30% retained. Effect: changes which family wins, and flips the easy-versus-hard direction.
- **embedding** — Role: the geometry that every training-free, coverage, and label-free method operates in. How to set: prefer a transferable self-supervised or vision-language encoder over a task-trained backbone. Default/range: the survey names DINO/DINOv2 and CLIP-style encoders as the current defaults. Effect: dominant. The survey shows the same selector's results moving with the backbone, and calls brittle representations the failure mode of label-free pipelines.
- **coverage_radius** — Role: the `r` in the coverage definition. How to set: as a percentile of the pairwise distance distribution in your embedding, since the number is meaningless across metrics. Default/range: not prescribed. Effect: sets what "covered" means and therefore what the coverage number reports.
- **budget_split** — Role: how the budget divides between coverage and difficulty in a hybrid. How to set: the survey proposes hybrids and suggests the split should adapt with pool size and pruning ratio; it does not give values. Default/range: not established. Effect: the stated remedy for coverage collapse under hardest-first scoring.

## Validation checks
- Confirm the family label by asking what the method would do with a duplicated row. Scoring keeps both, coverage and submodular objectives keep one; if you cannot answer, the triple in step 1 is incomplete.
- Compare against random at the same budget before comparing against anything else. The survey keeps random as the reference precisely because it is competitive more often than expected.
- Report selection cost alongside downstream accuracy. The survey's timing comparison exists because a family can win on accuracy and lose on total budget.
- If the move is training-oriented, check that it still holds when the scoring model changes. The survey flags tight coupling to the scoring model and training recipe as a known fragility, and calls for benchmarks that vary architecture, fine-tuning protocol, and domain shift.

## Failure modes
- Hardest-first scoring collapses coverage and over-selects outliers, most visibly at high pruning ratios.
- Coverage-centric families preserve the modes and miss boundary refinement, which is the mirror-image failure.
- Pseudo-label-driven label-free pipelines inherit clustering error; the survey judges coverage in a strong embedding safer than hardness scoring on pseudo-labels.
- Forgetting counts are cheap but non-deterministic: they move with the learning-rate schedule and the seed.
- Submodular selection can become intractable when the retained set is still large in absolute terms, even at a high pruning ratio.
- GraNd is the most expensive method the survey timed — 125 minutes in its single-GPU comparison, and about 1.5 days for ImageNet-1K on one RTX A6000 — so its per-row gradient norms are a real budget line, not a preprocessing step.

## Adaptation notes for SWE trajectory selection
- The taxonomy transfers; the unit does not. Every method here scores a single labelled example. When a row is a whole multi-turn rollout, the row's length varies by an order of magnitude, and any signal that sums over the row — gradient norm, loss, sensitivity — is partly a length measurement. Normalize per row before ranking, or you will have built a length sorter with a coreset name.
- Class-balanced budgets, which most of these methods use implicitly, have no direct analogue. The nearest substitute is a budget per issue cluster or per repository; that is a coverage choice, and step 6's advice applies to it.
- Coverage is the family that survives contact with rollouts most cleanly, because it needs only an embedding and a metric. Embed the issue text or a trajectory summary, not the raw log: raw logs are dominated by tool output whose length swamps the semantic signal.
- Decision-boundary methods are the family that transfers worst. There is no classifier margin over a rollout, and the closest object — a verifier's pass probability — is a different quantity with different failure behavior.
- Forgetting counts need multiple epochs over the pool to accumulate. Trajectory SFT usually runs one to three epochs, so the signal may not have time to exist.
- The clean-data warning is sharper here, not softer. An outcome-verified pool still contains rollouts that passed for the wrong reason, and those are exactly the rows a hardest-first score promotes.

## Implementation notes
- The survey's own cost ordering, for selection plus training on one GPU: random, forgetting, GradMatch, Herding and CRAIG are cheapest; CAL, GLISTER, graph cut and facility location are mid-range; k-Center Greedy and DeepFool are considerably more expensive; GraNd is the most expensive.
- Lazy greedy is the standard speedup for submodular maximization and preserves the `1 - 1/e` guarantee; use it before considering an approximate objective.
- Similarity-matrix methods (facility location, graph cut, SIMILAR) cost quadratic memory in the ground set. Cluster or block the ground set before the matrix, not after.
- Cache the embedding once. Every training-free and label-free family in the taxonomy reads from it, so the encoder pass is amortized across the whole comparison rather than charged to one method.
- Pruning can beat power-law scaling: the survey states the pruned error exponent can exceed the unpruned one, which is why a good subset is not merely a cheaper subset. It is also why a bad subset is worse than a smaller random one.

## Evidence from the paper
- The contribution is the unification, not a result: three lines of work — training-free, training-oriented, and label-free — are placed under one taxonomy, with submodular formulations, bilevel optimization, and pseudo-labeling for unlabelled pools brought in from where earlier reviews left them out. No new method is proposed and no headline number is claimed.
- The paradigm table draws the boundaries the taxonomy depends on, separating coreset selection from active learning, semi-supervised selection, and dataset distillation by label assumption, output artifact, and training-signal access.
- The survey's practical verdict is regime-dependent: submodular and coverage objectives at high pruning ratios, score-based methods at low ones for efficiency, with the caution that submodular selection becomes intractable when the retained set stays large.
- It reports the difficulty direction as pool-size-dependent — easy and high-margin rows for small pools, hard and low-margin rows for large ones, with the pruning ratio rising as the pool grows — and observes the take-over near 10% retained on CIFAR-10.
- It measures selection cost as a first-class quantity and finds an order-of-magnitude spread across families, with GraNd at the expensive end by a wide margin.
- Its stated open problems are robustness under unknown outlier and noise rates, the coverage-versus-difficulty trade-off, and whether any family transfers across architectures and domains — the last of which it says current benchmarks do not test.

## Source paper
- **Title**: A Coreset Selection of Coreset Selection Literature: Introduction and Recent Advances
- **Year**: 2025
- **Venue**: arXiv preprint (cs.LG, cs.CV)
- **Paper ID**: arxiv-2505.17799v2
- **URL**: https://arxiv.org/abs/2505.17799
- **arXiv ID**: 2505.17799v2
