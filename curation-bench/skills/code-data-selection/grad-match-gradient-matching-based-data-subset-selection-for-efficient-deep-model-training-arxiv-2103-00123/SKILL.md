# GRAD-MATCH: Gradient Matching based Data Subset Selection for Efficient Deep Model Training

## One-line decision
Use this skill when you own the training loop and want a budgeted subset whose weighted gradient reproduces the full-data (or a clean validation set's) gradient; avoid it when you cannot compute per-example gradients on the pool, or when you need one static subset that outlives the checkpoint that chose it.

## Skill metadata
- **Skill type**: adaptive in-training subset selection by gradient matching
- **Paper kind**: method
- **Actionability**: high — the algorithm is fully specified, two hyperparameters carry the behaviour, and it ships in the CORDS toolkit
- **Evidence quality**: full_paper

## Goal
At a fixed budget k, choose a subset and one weight per selected element so that the weighted sum of their gradients is close in L2 to a target gradient — the full training gradient, or the gradient of a held-out validation set — and re-choose it periodically as the parameters move.

## Problem signature
- Modality: any loss-based supervised learner; validated on image classification (MNIST, CIFAR-10/100, SVHN, ImageNet-2012).
- Data state: fully labelled pool, no per-row metadata and no scores required.
- Scale regime: 60k to 1.4M rows; budgets of 1% to 30% of the pool.
- Model requirement: the model you intend to train, with per-example last-layer gradients readable mid-training.

## Use when
- You control training and can re-select every few epochs; the method is adaptive, not one-shot.
- You want the accuracy-per-wall-clock trade-off rather than the best possible subset.
- The training pool is biased (class imbalance) and you hold a clean validation set to point the match at instead.

## Do not use when
- You cannot backpropagate on the pool (closed-weight or API-only model).
- The run is too short to amortise selection over; the whole cost argument rests on selecting once per R epochs.
- You wanted a per-row importance score. This returns a set plus weights, and an element's weight is meaningful only relative to the rest of the set.

## Required inputs
- **training pool**: the labelled ground set, with per-example gradients computable.
- **model and loss at the current parameters**: selection happens mid-training, not before it.
- **budget k**: subset size, fixed for the whole run.
- **target gradient**: full training loss (isValid=0) or validation loss (isValid=1).

## Optional inputs
- **clean validation set**: only needed for the validation-matching variant; the paper splits 10% off the train set when none exists.
- **warm-start fraction**: how much of the budget to spend on full-data training before selection begins.
- **batch size B**: the ground set for the per-batch variant is mini-batches, not examples.

## Outputs
- **subset** of size k, refreshed every R epochs.
- **weight vector** over the selected elements; the training loss is weighted by it, not uniform.
- **achieved gradient error** E(X), a directly measurable diagnostic of whether selection worked.

## Assumptions and prerequisites
- The convergence bound assumes Lipschitz continuity, smoothness, or strong convexity of the loss. Deep networks satisfy none of these exactly; the bound motivates the objective rather than certifying the result.
- Last-layer gradients stand in for full gradients. This is an approximation adopted from prior work, not a proved equivalence.
- The subset stays fixed between selection rounds, so the weights must not be extreme — hence the regulariser.

## Procedure
1. **Choose the matching target**
   Action: Set isValid=0 to match the full training gradient, isValid=1 to match a clean validation set's gradient.
   Why: The convergence bound holds against whichever loss you match, so this choice decides what "converged" means.
   Note: The paper matches training gradients everywhere except class imbalance, where the training set is biased and the validation target is the only sensible one.
2. **Warm-start with full-data training**
   Action: Run full-data epochs first, then switch to subset training for a fraction of the budget.
   Why: Gradients from a randomly initialised model carry little signal, so early selection rounds pick near-arbitrary subsets.
   Note: The budget arithmetic is T_s = kappa*T subset epochs preceded by T_f = T_s*k/n full epochs, so at kappa=1/2 the warm-up and the subset training cost the same. Setting T_f large degenerates into full training with early stopping, which is one of the paper's own baselines.
3. **Compute the gradient representation**
   Action: Every R epochs, take per-example last-layer gradients; solve one matching problem per class, and within a class keep only that class's row of the last linear layer.
   Why: Full-parameter gradients make OMP slow and the gradient store large; the per-class split also caps memory.
   Note: This per-class-per-gradient form is the default the authors ship. The plain per-class variant scored higher but was slower than full training at a 30% budget, which defeats the purpose.
4. **Solve the matching problem with OMP**
   Action: Start with an empty set and residual equal to the target gradient; repeatedly add the element whose gradient has the largest absolute correlation with the residual, re-solve the regularised least-squares problem for all selected weights, and recompute the residual. Stop at k elements or when the error falls below the tolerance.
   Why: The regularised objective is weakly submodular, so greedy works; OMP gets the same style of guarantee without re-solving a least-squares problem for every candidate.
   Note: Re-solving for all weights after each addition is what separates OMP from plain greedy scoring. Skipping it turns the method into a one-shot gradient-correlation ranking with no error control.
5. **Prefer the per-batch variant**
   Action: Match the weighted sum of mini-batch gradients instead of per-example gradients, selecting k/B batches out of n/B.
   Why: It shrinks the OMP ground set by a factor of B and needs neither the per-class nor the per-gradient approximation.
   Note: In the paper this variant had the lower measured gradient error, the lower run-to-run variance, and roughly half the selection time of the per-example version. It is the variant to reach for first.
6. **Train on the weighted subset**
   Action: Shuffle the selected elements, form mini-batches, and run weighted mini-batch SGD for R epochs.
   Why: The weights are part of the approximation; dropping them breaks the gradient match the selection just optimised.
   Note: Selected mini-batches in the per-batch variant are used as-is, without re-shuffling across batches.
7. **Re-select and repeat**
   Action: Return to step 3 every R epochs until the epoch budget is spent.
   Why: The gradients that justified the subset go stale as the parameters move.
   Note: Count selection time inside every speedup you report; the paper does, including energy measured with pyJoules.

## Parameters to set
- **k (budget)** — Role: subset size, fixed across the run. How to set: as a fraction of the pool driven by your speedup target. Default/range: 1-10% on MNIST, 5-30% on CIFAR/SVHN, 5-30% on ImageNet. Effect: below ~10% the accuracy cost climbs quickly and run-to-run variance grows.
- **R (selection interval)** — Role: epochs between re-selections. How to set: as large as accuracy tolerates; it is the main cost lever. Default/range: 20 in every experiment; 5, 10, 20 studied. Effect: a 10% budget at R=20 matched a 5% budget at R=5 in accuracy while being faster, so buy budget before you buy selection frequency.
- **lambda (weight regulariser)** — Role: L2 penalty on the weight vector inside the matching objective. How to set: leave at the paper's value unless weights look degenerate. Default/range: 0.5, stable across budgets and datasets. Effect: at 0 the OMP solution puts large weight on a few elements that then dominate R epochs of training; too large over-constrains the weights and the match degrades.
- **epsilon (OMP tolerance)** — Role: stopping criterion on the gradient error. How to set: set it small and forget it. Default/range: 1e-10 in the released settings; performance was flat for any epsilon <= 0.01. Effect: with a fixed cardinality budget it rarely binds.
- **kappa (warm-start fraction)** — Role: split between full-data warm-up and subset training. How to set: keep the halves balanced. Default/range: 1/2. Effect: too small gives selection a bad starting model; too large collapses onto early-stopped full training.
- **isValid (matching target)** — Role: match training gradients or validation gradients. How to set: validation whenever the training distribution is not the one you want. Default/range: training by default. Effect: it is the only knob that makes the method robust to a skewed pool.

## Validation checks
- Log the achieved gradient error at each selection round and compare it against a random subset of the same size. That number, not accuracy, is what the method optimises.
- Always run random selection at the same k and the same R, plus full training early-stopped to the same wall clock. Both are strong and both are in the paper's baseline set.
- Include selection time and gradient-storage time in every reported speedup.

## Failure modes
- Selection cost swamps training cost when R is small or the ground set is per-example. The plain per-class variant was slower end-to-end than full training at a 30% budget.
- Storing per-example gradients is the binding constraint at scale: in the paper's runs the competing methods CRAIG and GLISTER could not be run on ImageNet at all for memory and time reasons.
- Matching the training gradient faithfully reproduces the training set's bias, imbalance included; only the validation target escapes this.
- Small budgets are high variance. Standard deviation across seeds grew as the subset shrank for every strategy tested; warm-start and the per-batch variant both reduced it.
- Weights are silently discarded by many training harnesses that assume a uniform mean-reduced loss. The subset without its weights is not the object the algorithm selected.

## Adaptation notes for code data selection
- Rows are instruction/response pairs, so the per-example "gradient" is a sum over response tokens. Decide explicitly whether to sum or mean over tokens: summing lets long responses dominate the match, and long responses are exactly what a code pool is full of.
- The last-layer analogue is the vocabulary projection, whose gradient is (softmax - one-hot) outer-product hidden state, dimension |V| x d. That is far larger than a classifier head, so store the low-rank factors rather than the materialised gradient, and prefer the per-batch variant, whose ground set is small enough to make the size manageable.
- There are no classes, so the per-class decomposition has no direct analogue. The usable substitute is a per-block decomposition over language, repository, or task tag — it plays the same role of capping memory and pinning the subset's composition.
- The validation-matching variant is the one that transfers: point it at held-out instruction/response pairs from the task you are training for, and it becomes target-aware selection rather than pool compression.
- The subset is checkpoint-specific. A subset chosen while fine-tuning a 7B model is not a dataset you can publish and reuse for a different base model.

## Implementation notes
- Cost per selection round: one forward/backward pass over the pool for last-layer gradients, plus one OMP solve per class (or one over the mini-batch ground set), amortised over R epochs of training.
- The per-batch variant reduces the number of OMP rounds by a factor of the batch size and, in their measurements, roughly halves the selection time relative to the per-example version at similar gradient error.
- Released as part of the CORDS toolkit alongside CRAIG and GLISTER, so the baselines come with it.

## Evidence from the paper
- The framing result is a convergence bound for *any* adaptive subset-selection algorithm: the excess loss decomposes into the usual gradient-descent term plus a time-averaged gradient-matching error. Every design decision in the method follows from minimising that second term directly rather than an upper bound on it.
- The regularised matching objective is weakly submodular, which gives OMP a (1 - exp(-lambda/(lambda + k*grad_max^2))) approximation guarantee, and a set-cover style bound when run to a tolerance instead of a cardinality.
- On ResNet-18 with a 30% budget the warm per-batch variant reached roughly 3x speedup for about 1% accuracy loss on ImageNet, CIFAR-10 and CIFAR-100; smaller budgets bought more speed at a few points of accuracy. Running the 30% subset for 30-50 extra epochs matched full-data accuracy while still being 2.5x faster overall.
- It beat CRAIG, GLISTER, random selection and early-stopped full training across datasets; the gain over CRAIG, GLISTER and early-stopped full training was significant under a one-tailed Wilcoxon signed-rank test at p = 0.01.
- Directly minimising the error pays off in the quantity it optimises: measured gradient error was lower than CRAIG's, which minimises an upper bound, and far lower than GLISTER's at a 1% budget — which the authors offer as the explanation for GLISTER's weakness at tiny budgets.
- Under class imbalance (90% of instances removed from 30% of classes), matching the clean validation gradient beat every baseline, and on MNIST beat training on the full imbalanced data.

## Source paper
- **Title**: GRAD-MATCH: Gradient Matching based Data Subset Selection for Efficient Deep Model Training
- **Year**: 2021
- **Venue**: ICML 2021 (PMLR 139)
- **Paper ID**: arxiv-2103.00123
- **URL**: https://arxiv.org/abs/2103.00123
- **arXiv ID**: 2103.00123v2
