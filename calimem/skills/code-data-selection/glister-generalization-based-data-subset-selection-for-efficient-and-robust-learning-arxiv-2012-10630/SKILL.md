# GLISTER: Generalization based Data Subset Selection for Efficient and Robust Learning

## One-line decision
Use this skill when you hold a small clean set that represents the target you actually care about and want the training subset chosen to maximise likelihood on it; avoid it when no such set exists, because the validation set is the entire selection signal and a bad one selects for the wrong thing.

## Skill metadata
- **Skill type**: bi-level, validation-driven adaptive subset selection
- **Paper kind**: method
- **Actionability**: high — the bi-level objective collapses to a per-example gradient dot product that is a few lines of code
- **Evidence quality**: full_paper

## Goal
Choose the subset of the training pool whose trained model scores best on a held-out set, by approximating that bi-level problem with a one-step lookahead and a greedy solver cheap enough to run inside an ordinary training loop.

## Problem signature
- Modality: any loss-based learner; validated on tabular UCI/LIBSVM sets with shallow nets, and on MNIST and CIFAR-10 with LeNet and ResNet-18.
- Data state: labelled pool that may be noisy or imbalanced, plus a separate clean held-out set.
- Scale regime: thousands to tens of thousands of rows; budgets of 10%, 30%, 50%.
- Model requirement: the model being trained, with per-example gradients readable mid-training.

## Use when
- You can name the target distribution and can put a few hundred representative rows aside for it.
- The pool is noisy, imbalanced, or off-distribution, and you want selection to correct for it rather than reproduce it.
- You are doing batch active learning and need a query criterion that is aware of the downstream objective.

## Do not use when
- You have no held-out set that represents the target, or the only candidate is too small to point at without overfitting to it.
- Removing rows to build the validation set costs you more than selection returns — the held-out set comes out of the same pool.
- You cannot compute per-example gradients on the pool.
- You want a subset transferable across models: the selection is scored against one checkpoint and one architecture.

## Required inputs
- **training pool**: labelled candidate rows.
- **validation set**: held out, clean, and drawn from the distribution you want to do well on. This is the target-task query set; its composition is the objective.
- **budget k**: number of rows to select.
- **model, loss, and learning rate at the current parameters**: the lookahead uses the actual step size.

## Optional inputs
- **regulariser R(S)**: a facility-location function over training features, or a random function, added to the objective.
- **unlabelled pool**: for the active-learning variant, scored with the model's own hypothesised labels.

## Outputs
- **selected subset**, refreshed every L epochs and used unweighted for training.
- **per-example lookahead scores**, the greedy gains, which are usable as a standalone ranking.

## Assumptions and prerequisites
- One gradient step is taken as a stand-in for solving the inner training problem. Everything downstream inherits that approximation.
- The validation set is assumed clean and representative; the paper's robustness results all rest on that asymmetry against a noisy or imbalanced training pool.
- The submodularity results are proved for specific losses — negative logistic, squared, hinge, perceptron give submodular objectives; cross-entropy gives only weak submodularity.

## Procedure
1. **Build the validation set that defines the target**
   Action: Hold out a clean set from the distribution you want to perform on; the paper splits 10% off the training data when no split is provided.
   Why: The outer objective is likelihood on this set, so it is the only place the notion of "good data" enters.
   Note: In the robustness experiments the validation set is clean and balanced while the training pool is noisy and imbalanced. That contrast is the mechanism, not a detail of the setup.
2. **Write the bi-level objective**
   Action: Maximise validation log-likelihood of the parameters obtained by training on the subset, over subsets of size at most k.
   Why: It states the thing you actually want — generalisation — instead of a proxy for it.
   Note: The inner argmax has no closed form for general losses, and the discrete problem is NP-hard in general, so the objective is never solved as written.
3. **Replace the inner problem with a one-step lookahead**
   Action: Approximate the trained parameters by a single gradient ascent step on the subset from the current parameters, and score a subset by the validation log-likelihood at those stepped parameters.
   Why: It turns an intractable nested optimisation into a set function that can be evaluated.
   Note: This is the same meta-approximation used by learning-to-reweight methods; the difference is that the outcome here is a discrete subset rather than continuous weights.
4. **Cut the evaluation cost three ways**
   Action: Use last-layer gradients; take the Taylor expansion of the lookahead, which reduces the marginal gain to a dot product between an example's training gradient and the current validation gradient; and recompute the validation gradient only r times instead of once per greedy pick.
   Why: Without these, selection costs more than the training it is supposed to save.
   Note: The Taylor form is the operational core — cache each example's gradient once per selection round, recompute the validation gradient only when it goes stale, and the whole selection is a matrix-vector product plus a top-k.
5. **Maximise greedily**
   Action: Run lazy greedy or stochastic greedy on the resulting set function; between validation-gradient refreshes the objective is modular, so the greedy step degenerates to taking the top k/r scores.
   Why: The objective is (weakly) submodular for the common losses, so greedy carries a 1 - 1/e style guarantee.
   Note: Do not combine the stale-gradient trick with stochastic greedy — the paper reports considerable accuracy loss, because stochastic greedy samples a small candidate pool and the stale trick then picks many items from it at once. Pair the stale trick with plain greedy instead.
6. **Regularise if the validation set is small**
   Action: Add a facility-location term over training features, or a random term, to the objective.
   Why: The unregularised objective can overfit a small held-out set, especially at larger budgets where there is room to indulge it.
   Note: With the random regulariser the coefficient sets what fraction of the subset is drawn at random, which is a directly interpretable dial; with facility location it is a weight and needs a much larger value.
7. **Train, then re-select every L epochs**
   Action: Train on the subset for L epochs, then re-run selection at the new parameters.
   Why: The lookahead is anchored at the current checkpoint and goes stale as training proceeds.
   Note: For the active-learning variant the same routine runs over the unlabelled pool with hypothesised labels, selecting a batch to send for annotation rather than a training subset.

## Parameters to set
- **k (budget)** — Role: rows selected. How to set: driven by your speedup target. Default/range: 10%, 30%, 50% in the experiments. Effect: at 50% the method was close to full-data accuracy; the accuracy cost grows as the budget shrinks.
- **L (selection interval)** — Role: epochs between re-selections. How to set: as large as accuracy tolerates. Default/range: 20 everywhere; 20, 35, 50 studied. Effect: below 20 the accuracy gain did not repay the cost; above 20 accuracy degraded.
- **r (validation-gradient refreshes)** — Role: how many times the validation gradient is recomputed inside one greedy run. How to set: small for cheap models, large for expensive ones. Default/range: about 0.03k for shallow models, about k for deep ones. Effect: r = 0.03k gave roughly a 30x speedup over the plain Taylor version at the same accuracy on their small models.
- **lambda (regulariser weight)** — Role: trade-off between the validation objective and the diversity term. How to set: balance the two contributions rather than tuning it. Default/range: 0.9 with the random regulariser, 100 with facility location. Effect: with the random regulariser it directly controls the random fraction of the subset.
- **eta (lookahead step size)** — Role: the step used in the one-step approximation. How to set: the training learning rate. Default/range: matches the optimiser. Effect: it scales the gradient dot product uniformly, so it changes the magnitude of gains far more than their ranking.
- **greedy variant** — Role: lazy versus stochastic greedy. How to set: stochastic greedy for deep models, plain greedy when using the stale-gradient trick. Default/range: stochastic greedy with the Taylor approximation for deep models. Effect: stochastic greedy is linear time; lazy greedy is amortised near-linear but O(nk) in the worst case.

## Validation checks
- Check the sign of the dot product between the validation gradient and the selected subset's training gradient. The paper's monotone-decrease result requires it to be non-negative at every epoch; if it is negative your subset is pulling away from the target.
- Keep a test set entirely separate from the validation set. Once selection maximises validation likelihood, validation numbers are no longer an unbiased estimate.
- Under imbalance, compare against a random baseline that already matches the validation class prior, not against plain uniform random. The paper deliberately strengthened its random baseline this way.
- Report speedups with selection time included.

## Failure modes
- Overfitting to the validation set, which is why the regularised variants exist and why they helped most at larger budgets.
- Selection cost dominating training. Without the Taylor approximation the greedy loop pays a factor of the validation-set size per candidate, which can exceed the cost of the training run it replaces.
- Weakness at very small budgets: the follow-up GRAD-MATCH paper measured a much larger gradient-matching error for GLISTER at a 1% budget and higher seed-to-seed variance than random, and attributes its poor accuracy in that regime to this.
- The negative-squared-loss objective is not monotone, so the greedy guarantee drops to 1/e with a randomised greedy algorithm; cross-entropy is only weakly submodular.
- A validation set that quietly overlaps your evaluation set turns the method into a leakage-selection machine, because it is optimising for exactly that overlap.

## Adaptation notes for code data selection
- The validation set is the target-task query set. For code, that is a held-out block of instruction/response pairs from the capability you are training toward — a language, a repository style, a task family. Composing it is the real work; the algorithm is downstream of that choice.
- Log-likelihood on held-out data is the natural language-model objective, so nothing has to be reshaped: the outer loss is held-out token NLL. But the submodularity proofs cover classification losses, and per-token cross-entropy over a vocabulary is at best the weakly submodular case, so treat the greedy guarantee as heuristic here.
- The operational form is one score per candidate row: the dot product of its per-example training gradient with the validation-set gradient at the current checkpoint. That score is computable independently of the greedy machinery and is the piece most worth porting.
- Sum-over-token gradients let long responses dominate the dot product. Normalise per token, or measure the correlation between your score and response length before trusting it.
- The active-learning variant maps onto choosing which unlabelled prompts to send for expensive annotation or for teacher-model generation, scored with the current model's own outputs as stand-in labels.

## Implementation notes
- Full training costs one backward pass per row per epoch. Selection with the Taylor approximation costs, per selection round, one last-layer gradient per pool row plus r validation-gradient recomputations, and it happens only every L epochs.
- The stale-gradient trick turns the greedy step into a top-(k/r) selection over precomputed scores, so most of the selection round is a single dense matrix-vector product.
- The subset is used unweighted, unlike gradient-matching methods, which is one reason its bound is weaker but its training loop simpler.

## Evidence from the paper
- The contribution is the formulation: subset selection as a mixed discrete-continuous bi-level problem whose outer objective is held-out likelihood, not training-set fit. Selecting for the training set and selecting for a held-out set are different problems, and the paper is the argument that the second is the one worth solving.
- The discrete inner problem is NP-hard in general, but becomes cardinality-constrained submodular maximisation for negative logistic, squared, hinge and perceptron losses, and weakly submodular for cross-entropy, which is what licenses greedy.
- On CIFAR-10 the reported speedups were roughly 6x, 2.5x and 1.5x at 10%, 30% and 50% budgets for about 3%, 1.2% and 0.2% accuracy loss, with selection time counted; MNIST gave about 3x at a 10% budget for 0.2%.
- The robustness result is the stronger one. Under 30% label noise the method beat baselines by more than 10% on one dataset and beat training on the full pool, because selection filters the noise the full pool contains. Under class imbalance it beat baselines that had themselves been given knowledge of the imbalance.
- Extended to batch active learning with hypothesised labels, it outperformed BADGE and FASS on the datasets tested.
- Ablations settled the two cost knobs: L = 20 and r near 3% of k gave the best time-accuracy trade-off, and the facility-location and random regularisers helped mainly at larger budgets, consistent with validation overfitting being a budget-dependent problem.

## Source paper
- **Title**: GLISTER: Generalization based Data Subset Selection for Efficient and Robust Learning
- **Year**: 2021
- **Venue**: AAAI 2021 (Proceedings of the AAAI Conference on Artificial Intelligence 35(9), 8110-8118)
- **Paper ID**: arxiv-2012.10630
- **URL**: https://arxiv.org/abs/2012.10630
- **arXiv ID**: 2012.10630v4
