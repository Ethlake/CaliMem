# GRAD-MATCH: Gradient Matching based Data Subset Selection for Efficient Deep Model Training

## One-line decision
Use this skill when you can afford per-row gradients under the model you are actually training and want a weighted subset whose gradient reproduces the full pool's, re-chosen periodically as training moves. Avoid it when you train for too few epochs to re-select, or when a per-row gradient is not a well-defined object at your row granularity.

## Skill metadata
- **Skill type**: adaptive-gradient-matching-subset-selection
- **Paper kind**: operational-method
- **Actionability**: high
- **Evidence quality**: full_paper

## Goal
Choose a subset and a weight per selected row so that the weighted sum of their gradients approximates the gradient of the full training set — or of a clean validation set — at the current parameters, and refresh that choice as the parameters move.

## Problem signature
- Modality: labelled examples with a differentiable per-example loss. The paper's experiments are image classification (MNIST, CIFAR-10, CIFAR-100, SVHN, ImageNet-2012) with LeNet and ResNet-18.
- Data state: a fully labelled pool, optionally class-imbalanced; no quality labels and no scoring pass required.
- Scale regime: 60K to 1.4M examples, at retained fractions of 1% to 30%.
- Model requirement: the training model itself, mid-training. Selection reads gradients from the live parameters, not from a proxy or a precomputed pass.

## Use when
- Your bottleneck is training wall-clock or energy, and you want the subset to track the optimizer rather than a fixed notion of difficulty.
- You train long enough that the subset can be re-selected several times.
- You have a clean validation set and a biased training pool; matching validation gradients is the built-in switch for that case.

## Do not use when
- You cannot hold one gradient vector per candidate row in memory. The whole engineering story of this method is about shrinking that vector.
- Your training run is one or two epochs. With no re-selection the method degenerates to a single-shot coreset at one checkpoint, which is not what the convergence argument covers.
- You need generalization guarantees. Matching the training gradient optimizes the update direction; the paper's own framing is that the validation variant, not the training one, is what targets a held-out objective.

## Required inputs
- **pool**: the candidate rows, with per-example losses computable under the current model.
- **model_state**: live parameters `theta_t`. The residual and every candidate score are evaluated at these parameters and are stale the moment they change.
- **target_gradient**: the summed gradient of either the full training set or the validation set, at the same `theta_t`. This is the vector being reconstructed.
- **budget**: the subset size `k`, fixed for the run.
- **weighted_trainer**: a training loop that applies a per-row (or per-batch) scalar weight to the loss.

## Optional inputs
- **validation_set**: a clean held-out set. Supplying it flips the matching target and is the paper's prescription under class imbalance.
- **warm_start_fraction**: run some full-data epochs before selection begins.

## Outputs
- **subset**: `k` selected rows, or `k/B` selected mini-batches in the per-batch variant.
- **weights**: one scalar per selected element, produced by the least-squares step and applied directly in the loss.
- **selection_schedule**: which subset was in force during which epochs, since the subset changes only every `R` epochs.

## Assumptions and prerequisites
- The convergence bound for any adaptive selection scheme carries one extra additive term, the gradient-matching error averaged over iterations. Minimizing that term is the entire justification for the objective.
- The subset is used with weights. Dropping the weights and training uniformly discards the part of the solution the least-squares step produced.
- The subset size is fixed across the run; the method does not grow or shrink the budget adaptively.
- Selection cost counts against the budget. The paper includes it in every wall-clock and energy figure it reports.

## Procedure
1. **Pick the matching target**
   Action: Match the full training-set gradient by default. Match a clean validation set's gradient instead when the training pool is biased.
   Why: The error term in the convergence result is defined against whichever loss you name; both instantiations are covered.
   Note: This is a one-bit flag in the algorithm, and it is the only place a held-out set enters. Under class imbalance the paper uses the validation target because the training gradient is the thing that is distorted.
2. **Warm-start on the full pool**
   Action: Train on all the data for the first stretch, then begin selecting. Size the warm-up so the subset phase is a `kappa` fraction of total epochs.
   Why: Gradients at a random initialization carry little information about which rows matter, so early selection wastes the budget it spends.
   Note: The effect is strongest at small budgets. Pushing the warm-up too long turns the run into full training with early stopping, which the paper carries as a separate baseline for exactly this reason.
3. **Every `R` epochs, compute the gradients**
   Action: At the current parameters, compute a gradient per candidate row and the summed target gradient.
   Why: The residual that drives selection is defined at `theta_t`; a subset chosen at one checkpoint is only approximately right at the next.
   Note: This is the affordability decision, and it is made here rather than in the solver. The paper's default keeps only last-layer gradients, splits the problem per class so only one class's rows are in memory at a time, and keeps only that class's slice of the last linear layer. All three are approximations, applied together, and named as the reason the method scales.
4. **Solve for the subset with orthogonal matching pursuit**
   Action: Start with an empty set and the residual equal to the target gradient. Repeatedly add the row whose gradient has the largest-magnitude inner product with the current residual, re-solve the regularized least-squares problem for the weights over all selected rows, and recompute the residual. Stop at `k` rows or when the error falls below the tolerance.
   Why: The maximization form of the objective is weakly submodular, so a greedy method has an approximation guarantee — but plain greedy would evaluate the marginal gain roughly `n*k` times, each one a least-squares solve. OMP gets the guarantee at one solve per added element.
   Note: The re-solve after each addition is what separates this from a top-k over inner products. Without it, correlated rows get selected repeatedly because nothing subtracts what the previous pick already explained.
5. **Consider selecting mini-batches instead of rows**
   Action: In the per-batch variant, the ground set is mini-batches; match the weighted sum of mini-batch gradients to the same target and weight each selected batch.
   Why: The ground set shrinks by the batch size, so the number of OMP rounds falls by the same factor.
   Note: This is the variant that scaled in the paper's experiments, and it needed none of step 3's per-class and per-gradient approximations because its ground set was already small. It also produced lower measured gradient error and lower run-to-run variance than selecting individual rows.
6. **Train on the weighted subset until the next selection**
   Action: Shuffle the selected rows, split into mini-batches, and run weighted mini-batch SGD. Reuse the same subset and weights for all epochs until `t mod R == 0` again.
   Why: Holding the subset fixed between selections is what makes total selection cost negligible against training cost.
   Note: The paper changes nothing else about training — same optimizer, learning rate, schedule, and epoch count as full training. Each epoch is simply smaller, and that is where the speedup comes from.
7. **Account for selection time in every comparison**
   Action: Report wall-clock and energy including the selection passes, and compare against full training truncated to the same budget, not against full training to convergence.
   Why: A selection method that ignores its own cost can look like a win while being slower end to end.
   Note: The paper's "full training with early stopping" baseline exists to close this loophole, and it is the baseline a weak selector loses to first.

## Parameters to set
- **k (budget)** — Role: subset size, fixed for the run. How to set: from your compute target; the accuracy cost is smooth in `k`. Default/range: the paper used 1–10% for MNIST, 5–30% for ImageNet, and 5–30% elsewhere. Effect: at 30% the paper saw roughly 3x speedup for about a point of accuracy on ResNet-18; at 10% the speedup grows and the drop grows with it.
- **R (selection interval)** — Role: epochs between re-selections. How to set: large enough that selection cost stays small against training cost. Default/range: 20 in all the paper's experiments; swept over 5, 10, 20. Effect: trades selection frequency against budget. The paper found a 10% subset at `R=20` matched a 5% subset at `R=5` in accuracy while being cheaper, because it ran fewer selections.
- **lambda (weight regularizer)** — Role: penalizes large weights in the least-squares solve. How to set: leave at the paper's value unless you see single rows dominating. Default/range: 0.5, reported as stable across subset sizes and datasets. Effect: single-peaked. At zero, OMP overfits the residual by assigning large weights to individual rows or batches; too large, and the weights are over-constrained and the solve degrades.
- **kappa (warm-start fraction)** — Role: the share of epochs spent on the subset rather than the full pool. How to set: the paper's sweep found the middle best. Default/range: 1/2. Effect: too small leaves selection working from an uninformative model; too large approaches early-stopped full training.
- **epsilon (tolerance)** — Role: stopping threshold on the residual error. How to set: set it small and stop worrying about it. Default/range: 1e-10 in the experiments; the paper reports the result is insensitive as long as it is small. Effect: with a small value, `k` is the binding constraint and the tolerance rarely fires.

## Validation checks
- Measure the gradient-matching error itself, not only downstream accuracy. It is the quantity being optimized, and it is what distinguishes this method from the upper-bound-minimizing alternatives.
- Inspect the weight distribution after a solve. A few rows carrying most of the mass means `lambda` is too small for your pool.
- Check that accuracy at your budget beats both a random subset and full training truncated to the same wall-clock. Beating only the first is not a result.
- Re-run at two seeds at small budgets. The paper reports variance rising as the subset shrinks, with warm-start and per-batch variants both reducing it.

## Failure modes
- Memory is the binding constraint before compute is. In the paper, the two competing methods it compares against could not run on ImageNet at all for memory and time reasons, while the per-batch variant could.
- Selecting without weights, or with weights the trainer silently ignores, breaks the objective while leaving the pipeline apparently working.
- A stale subset behaves like a fixed coreset: if `R` approaches the total epoch count, the adaptivity that the convergence argument relies on is gone.
- Matching the training gradient on a biased pool reproduces the bias faithfully — that is what gradient matching does. The validation target exists for this case.
- The last-layer and per-class approximations are not free; they are the reason the method is affordable and also the reason the matched gradient is not the full gradient.

## Adaptation notes for SWE trajectory selection
- A per-row gradient for a rollout is a fundamentally different object from one for a labelled example. A rollout's gradient is the sum of per-token gradients over a token count that varies by an order of magnitude across the pool, so its norm is partly a length measurement. The OMP step picks by largest inner product with the residual, which rewards magnitude directly — run it on summed gradients and it will select long rollouts first for reasons that have nothing to do with quality.
- Normalize before matching. Dividing each row's gradient by its supervised-token count makes rows comparable, but it also changes what is being reconstructed: the target is then a mean-of-means, not the pool's true summed gradient. Decide which object you want and state it, because the paper's convergence argument is about the summed one.
- The last-layer trick does not transfer at face value. For a classifier the last linear layer is small; for a language model it is the vocabulary-sized output head, and one gradient there per row is far larger than the per-class slice that made the paper's memory arithmetic work. The per-class decomposition has no analogue either — there are no classes to split on.
- The per-batch variant is the one worth porting. Packed training batches are already the unit your trainer moves, the ground set shrinks by the batch size, and it sidesteps the per-class approximation entirely. The cost is that you select batches, so packing determines what can be selected together.
- Re-selection cadence is the hard constraint. Trajectory SFT commonly runs one to three epochs; at `R=20` there would be no second selection at all. Either shorten `R` to a fraction of an epoch and pay the selection cost more often, or accept that you are running one-shot selection at a single checkpoint and stop describing it as adaptive.
- The validation-target switch is the most portable part. If you hold out a small set of trajectories you trust — verified, human-reviewed, or from a stronger agent — matching its gradient rather than the pool's is a direct way to steer selection toward the behavior you want, and it needs no per-class machinery.

## Implementation notes
- Compute the target gradient once per selection round and reuse it across the whole OMP run; it does not change while the parameters are frozen. The residual update after each addition is cheap, the least-squares re-solve is not, which is another argument for the smaller per-batch ground set.
- Warm-start length is derived, not chosen independently: the paper sets the full-training epochs from the subset-phase length and the retained fraction, so a change to `k` changes the warm-up too.
- The reference implementation ships in the CORDS toolkit, which the paper points to for both this method and the baselines it compares against.
- The paper's speedups are measured with selection included, on a single GPU, with energy tracked as well as time. If you report only the training-loop saving you are reporting a different number than the paper did.

## Evidence from the paper
- The starting point is a convergence result for adaptive subset selection in general, not for this method: any such scheme's bound carries an additive term equal to the average gradient-matching error. The method is then constructed to minimize that term directly rather than an upper bound on it, which is what the earlier facility-location-based approach did.
- The maximization form of the regularized objective is shown to be weakly submodular, which is what buys OMP an approximation guarantee; a set-cover variant bounds the subset size needed to reach a target error.
- On ResNet-18 across ImageNet, CIFAR-10 and CIFAR-100, a 30% subset gave about a 3x speedup for roughly a point of accuracy. Smaller budgets traded more accuracy for more speed. Running a 30% subset for a few dozen extra epochs matched full training's accuracy while still finishing about 2.5x faster — the trade is speed against epochs, not against a hard accuracy ceiling.
- Under class imbalance with the validation target and a warm start, the method beat every baseline including, in the strongly imbalanced cases, training on the entire dataset.
- The ablations were consistent rather than knife-edge: the regularizer's best value held across subset sizes and datasets, the warm-start fraction peaked in the middle, the tolerance did not matter once small, and the selection interval traded against budget rather than having an optimum of its own. Measured gradient error ranked the methods in the order the theory predicts, with the directly-optimizing variants below the upper-bound-minimizing ones and the per-batch variants below the per-row ones.

## Source paper
- **Title**: GRAD-MATCH: Gradient Matching based Data Subset Selection for Efficient Deep Model Training
- **Year**: 2021
- **Venue**: arXiv preprint (cs.LG); ICML 2021
- **Paper ID**: arxiv-2103.00123v2
- **URL**: https://arxiv.org/abs/2103.00123
- **arXiv ID**: 2103.00123v2
