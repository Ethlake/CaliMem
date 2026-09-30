# Data Shapley: Equitable Valuation of Data for Machine Learning

## One-line decision
Read this for the axiomatic argument and the model-dependence measurement, and price the estimator before proposing it: both of the paper's estimators value a unit by *retraining the model*, at a cost quadratic in the number of units, so the only tractable form is valuing a handful of groups rather than rows.

## Skill metadata
- **Skill type**: per-unit data valuation by expected marginal contribution, estimated by Monte-Carlo retraining
- **Paper kind**: operational-method — a valuation framework plus two estimators; the applications are demonstrations, not a selection recipe
- **Actionability**: low as a procedure — the estimator's cost is a retraining count and it scales quadratically; the axiomatic argument and the model-dependence result are usable on their own
- **Evidence quality**: full_paper (v1 and v2 both read; they are substantially different papers — see Source paper)

## Goal
Assign each training point a scalar value equal to its expected marginal contribution to a trained model's score, averaged over all subsets of the rest of the training set — so that the value is *equitable* (three axioms pin the formula uniquely) rather than a heuristic proxy like leave-one-out or leverage.

## Problem signature
- Modality: supervised `(x, y)` pairs. A **label and a labelled test set are structural requirements**, not conveniences: `V(S)` is the accuracy of a model trained on `S` and scored on held-out labelled data.
- Data state: fully labelled train set, fully labelled test set, and a learning algorithm `A` that can be retrained from scratch on any subset.
- Scale regime: individual-point valuation at n = 100, 1,000, 1,155, 3,000; group valuation at 22 centers and at 146 demographic bins over 60,000 rows. **No selection budget is defined and no result is reported at any fixed selection fraction** — the removal curves span 0-50% removed, and the adaptation recipe deletes all negative-value points and reweights the survivors.
- Tasks and models: tabular and image classification with labelled test sets — UK Biobank phenotypes, spam bag-of-words, flower photos, Fashion-MNIST, Dog-vs-Fish, CelebA/LFW+A/PPB faces, HAM10000 dermoscopy, veterinary notes tagged with ICD codes. Learners are logistic regression, multinomial logistic regression, multinomial Naive Bayes, random forest, KNN, gradient boosting, a 1-conv/2-dense CNN, and three pretrained networks (Inception-V3, Inception-Resnet-V1, an LSTM) used **with all layers frozen but the top**. There is no language-model finetuning anywhere in it.
- Model requirement: `A` must be cheap to refit thousands of times. The object refit inside the estimator is always a linear or shallow head.

## Use when
- You need the *argument*, not the number: Proposition 2.1 shows that any valuation satisfying (1) null point ⇒ zero value, (2) symmetry, (3) additivity over test points must be `φ_i = C · Σ_{S⊆D−{i}} [V(S∪{i}) − V(S)] / C(n−1,|S|)`. Any cheaper scheme violates one of the three, and the paper names which.
- You are valuing a **small number of groups**, not rows. Group Shapley substitutes group `i` for point `i` in Algorithm 1 unchanged, and a free provenance partition makes it the only form with a finite cost.
- You want a documented reason to distrust leave-one-out. Removing the top-valued half of a train set collapses accuracy under Shapley values and barely moves it under LOO, which stays close to random.
- You want the evidence that **data value does not transfer across model classes**. That result argues against reusing any per-row score computed with a different model, cached influence scores and embedding-similarity scores included.

## Do not use when
- Your `V(·)` call is expensive. A training run plus an evaluation, called between `10^5` and `10^12` times, is the whole method.
- Your rows are unlabelled. There is no `y` to hold out and no `V(S)` that does not require a full training run.
- You want a *selection* rule. The paper never selects a budgeted subset; its experiments remove 0-50% of the train set, or delete negative-value points and reweight the survivors.
- Your model is deep. G-Shapley, the cheap estimator, agrees with TMC-Shapley at ρ = 0.94-0.97 on logistic regression and at 0.57-0.62 on the CNN and deep-feature tasks; the approximation degrades exactly toward larger models.

## Required inputs
- **D**: the train set, as `n` valuable units. Units may be points or groups; the algorithm is identical.
- **A**: a learning algorithm that can be refit from scratch on an arbitrary subset. The released code calls `sklearn.base.clone` — a fresh model every call, no warm start.
- **V**: a performance oracle. It is called once per unit per permutation, so its per-call cost sets the budget.
- **performance tolerance**: the truncation threshold. Released default `tolerance=0.01`, applied as `|V(S) − mean_score| ≤ tolerance · mean_score`, with `mean_score` computed by bagging the test set 100 times.
- **err**: the convergence threshold. Paper: `(1/n) Σ_i |φ_i^t − φ_i^{t−100}| / |φ_i^t| < 0.05`.

## Optional inputs
- **a group partition** (provenance, site, demographic bin), which is what makes the cost finite at all.
- **a truncation counter** — how many consecutive within-tolerance positions end a permutation early (the released code requires six; Algorithm 1 as printed implies one) — and, for G-Shapley only, its own learning-rate search, which lands on rates "bigger than ones used for multi-epoch model training".

## Outputs
- **a scalar value per unit** — the estimated expected marginal contribution to `V`.
- **a ranking** whose two ends behave differently: the removal curves for lowest-value and highest-value units diverge, and that divergence is the evidence the ranking is real.
- **a negative-value set**: the units whose removal is predicted to help.

## Assumptions and prerequisites
- `V` is responsive enough that differences between subsets are signal. Values inherit the metric's noise floor, and a metric pinned at its floor assigns every unit zero value — correctly and uselessly.
- `A` retrains from scratch on any subset; there is no warm-start variant in the paper or the code.
- Values are tied to `A` and `V` and are invalidated when either changes: "A datum that is not valuable for one context could be very valuable if the context changes".
- The unit set is fixed before valuation begins, because the axioms are stated over a fixed set of units.

## Procedure
1. **Decide the unit first, because it decides the cost**
   Action: choose rows or groups. Cost is quadratic in the number of units either way, so this is the only decision with an order-of-magnitude effect.
   Why: nothing between row-level and group-level is cheaper in kind.
   Note: with a free provenance partition, the group form is a one-line substitution into Algorithm 1.
2. **Fix `V`**
   Action: define one call as train-on-subset plus evaluate, and fix every hyperparameter and eval setting before the first call.
   Why: values are defined against a specific `A` and `V`.
   Note: changing the learning rate, the adapter rank, or the eval set invalidates every value computed so far.
3. **Establish `V(∅)` and `V(D)`**
   Action: evaluate the untrained model and the full-data model.
   Why: marginal contributions are meaningless without both endpoints, and `V(D)` is what the truncation test compares against.
   Note: both are usually worth running anyway as the baselines of any selection experiment.
4. **TMC-Shapley (Algorithm 1)**
   Action: for `t = 1, 2, …`: draw a random permutation `π^t` of the units; set `v_0^t = V(∅)`; for `j = 1…n`, if `|V(D) − v_{j−1}^t| < tolerance` set `v_j^t = v_{j−1}^t` (truncate), else train on `{π^t[1..j]}` and evaluate to get `v_j^t`; update `φ_{π^t[j]} ← ((t−1)/t)·φ + (1/t)·(v_j^t − v_{j−1}^t)`. Stop when `err < 0.05`.
   Why: truncation is what keeps the inner loop from always costing `n` retrainings.
   Note: the released `one_iteration` does not break on the first within-tolerance step — it requires **six consecutive** within-tolerance positions. Copying Algorithm 1 literally truncates sooner than the code that produced the figures.
5. **G-Shapley (Algorithm 2), the gradient estimator**
   Action: replace "retrain on `{π[1..j]}`" with "take one SGD step on `π[j]` from the running parameters" and evaluate `V(θ_j^t)`.
   Why: it removes the training half of each call.
   Note: it **keeps the evaluation half**, so where evaluation is the expensive half it saves almost nothing; it also needs its own learning-rate search.
6. **If neither fits, name the descendant honestly**
   Action: a leave-one-group-out ablation over the largest few groups is affordable and carries no Shapley guarantee.
   Why: it samples a handful of the `n!` orderings the formula averages over.
   Note: label it an ablation, not a valuation — the paper's central argument is that the single ordering LOO uses is not representative.

## Parameters to set
- **unit granularity** — Role: what gets a value. How to set: coarsen until `3n²` calls to `V` is affordable. Default/range: points in the main experiments, groups in the group section. Effect: cost scales as n², so this parameter dominates every other.
- **iterations `T`** — Role: Monte-Carlo sample count. How to set: run to the convergence rule, not to a fixed count. Default/range: "convergence is reached with number of samples on the order n; usually **3n** Monte Carlo samples is sufficient" — measured at 4,000 and 1,500 for n = 1,000 on one task, 2,000 for both estimators on two others, 5,000 for n = 3,000. Effect: linear in the total cost.
- **tolerance** — Role: truncation aggressiveness. How to set: keep the released default unless you have measured the distortion. Default/range: 0.01. Effect: truncating at 25% of each permutation gives rank correlation ≈ 0.8 with the untruncated values — a 4x saving at a real cost in fidelity.
- **err** — Role: stopping rule. How to set: leave at the paper's value. Default/range: 0.05, on a 100-iteration trailing window. Effect: tightening it multiplies `T`.
- **estimator (TMC vs G)** — Role: cost/fidelity trade. How to set: by which half of a `V(·)` call is expensive for you. Default/range: TMC for fidelity, G where training dominates evaluation. Effect: the agreement between them degrades with model depth.

## Validation checks
- Before anything else, compute the number of `V(·)` calls your configuration implies — roughly `3n²` untruncated — and compare it to the runs you actually have. If it exceeds them, the configuration is not runnable and the check is finished.
- If you run a group ablation anyway, report `V(∅)` and `V(D)` alongside it; the marginal contributions are meaningless without both endpoints.
- For any per-row score cached from another mechanism, reproduce the cross-model correlation check in miniature: score a sample with two different scorers and report Spearman ρ. The paper's own cross-model ρ is 0.32-0.52 on average; a result in that band means the score is a property of the scorer, not of the data.
- If you run the removal direction on any score, run **both** directions. The paper's strongest single result is that the low-value and high-value curves diverge; a score that produces the same curve either way is ranking nothing.

## Failure modes
- **Reading "removing low-value data helps" as a general licence to prune.** That measurement is a few-hundred-feature logistic regression on 1,000 rows with a same-population test set. In that regime, deleting points the test set dislikes is partly deleting overfitting.
- **The reweighting confound in the adaptation results.** All three domain-adaptation gains come from deleting negative-value points **and** retraining with per-point weights proportional to value. The paper does not ablate the two halves, so under a select-rows-only action space their attribution is unmeasured.
- **Values are tied to `A` and `V` and change when either changes.** The paper is explicit about this and its cross-model table quantifies it.
- **G-Shapley's approximation is worst where large models live.** ρ 0.57-0.62 on the two deepest tasks against 0.94-0.97 on logistic regression. The estimator you reach for on cost grounds is the one whose fidelity degrades with depth.
- **The exactness check tops out at 14 points.** TMC against true Shapley is verified at n = 4…14 with logistic regression; nothing verifies the estimator at n = 1,000, let alone beyond.
- **Truncation's fidelity is measured on the whole ranking, not the tail.** 25% truncation costs ρ ≈ 0.8 globally, and a global ρ of 0.8 says very little about the extreme tail — which is exactly what a thin selection budget reads.

## Adaptation notes for instruction data selection
- **The valuable unit is the group, not the row, and that is forced by n² cost.** A provenance partition is usually free, and the paper's own group construction is a one-line substitution into Algorithm 1. Write the resulting call count down before proposing it.
- **A performance oracle usually exists for instruction tuning.** A benchmark suite is a legitimate `V` and the base model gives `V(∅)`, so this is a *cost* closure, not an availability closure. That distinction is worth making whenever someone proposes a "cheap Shapley-flavoured" variant: the flavour is not what is expensive, the retraining is.
- **There is no cheap approximation of this method.** The definition is stated in terms of retraining, so a substitute that drops `V` is asking a different question — "which sources overlap in coverage" is a coverage question, not a valuation. Say that rather than inventing one.
- **The model-dependence result is the transferable content.** Cached per-row scores (loss ratios, embeddings, similarity indices) are computed once with one model and reused across every later run; this is the closest published measurement of what that assumption costs, and it says: a lot, when the model class changes. It says nothing about the same-checkpoint case.
- **A benchmark pinned at its floor breaks the estimator before cost does.** A marginal contribution computed against a metric that does not move is zero regardless of the unit, and the null-point axiom then assigns zero value — correctly and uselessly. Any valuation inherits the aggregate's noise floor.
- **Length is invisible to this framework, and the unit definition is not.** A group-level value reflects both content and token count, so reallocating budget by value silently reallocates training tokens — log tokens with every `V(·)` call or the value is unattributable. At any granularity finer than the group, decide once whether a multi-turn conversation is one unit or several, because the axioms are stated over a fixed set of units.

## Implementation notes
- **The estimator's cost is a function of retrainings, and it scales as n².** Convergence needs on the order of `3n` Monte-Carlo permutations, and each permutation refits and re-evaluates at up to `n` positions, so the untruncated total is ~`3n²` calls to `V`. One call is a full retrain plus an evaluation.
- **The unit choice is the only lever on the exponent.** Valuing `G` groups instead of `n` rows costs `3G²`; there is nothing cheaper in kind between the two, and even a single permutation costs `n` calls — one Monte-Carlo sample, not an estimate. Leave-one-out costs `n+1` calls and is the cheap alternative the paper spends four pages arguing is inferior.
- **Truncation is a constant factor, not an order.** Cutting each permutation at 25% is a 4x saving, priced by the paper's own ablation at rank correlation ≈ 0.8 against untruncated values.
- **G-Shapley removes the retraining, not the evaluation.** It still evaluates once per unit per permutation, so the call count is unchanged at ~`3n²`; it saves whichever half of a call is the training half.
- **The measured anchor to scale from**: all experiments ran in under 24 hours on four 4-CPU machines except the CNN, which used "4 GPUs ... in parallel for 120 hours" — **480 GPU-hours at n = 1,000**, with a top-layer-only network whose `V` is a 1,000-point accuracy. Scale that by `(n/1000)²` and by the ratio of your own `V(·)` cost to theirs.

## Evidence from the paper
- **Proposition 2.1**: three axioms — null point ⇒ zero value, symmetry, additivity over test points — pin the valuation formula uniquely. Any cheaper scheme violates one of them, and the paper names which.
- **Removing the lowest-value points helps and removing the highest-value points hurts**, both by large margins against random removal on the same task; the two curves diverge, which is the paper's strongest single result and its own test that the ranking is real. Leave-one-out barely separates from random on that same task, which is the argument for the Shapley form over the cheap alternative.
- **Value does not transfer across model classes.** Spearman rank correlation of the same groups' values under different learners runs 0.18-0.80 (logistic regression versus random forest), −0.17-0.53 (logistic regression versus KNN) and 0.16-0.57 (random forest versus KNN), across ten tasks.
- **The two estimators agree on shallow models and disagree on deep ones**: G-Shapley versus TMC-Shapley Pearson 0.94-0.97 on logistic regression against 0.57-0.62 on the CNN and deep-feature tasks.
- **Exactness is verified only at tiny n**: TMC-Shapley against exact Shapley on synthetic sets of 4 to 14 points, Pearson 98.4%-99.5%. That is the only place exactness is checked.
- **The domain-adaptation demonstrations gained 8.2, 7.4 and 2.6 points** on three transfer tasks, all with top-layer-only training — but all of them delete negative-value points **and** reweight the survivors, and the two halves are never ablated.

## Source paper
- **Title**: Data Shapley: Equitable Valuation of Data for Machine Learning (as printed on the arXiv abs page; **the v2 HTML body is retitled "What is your data worth? Equitable Valuation of Data"** and is a partly different paper)
- **Year**: 2019 (v1 05 Apr 2019; v2 10 Jun 2019)
- **Venue**: ICML 2019, pp. 2242-2251 (per the authors' own BibTeX in the repo README)
- **Paper ID**: arxiv-1904.02868
- **URL**: https://arxiv.org/abs/1904.02868
- **Full text read**: https://arxiv.org/html/1904.02868v1 **and** https://arxiv.org/html/1904.02868v2 — **read both**. v1 carries the convergence-iteration counts, the `3n` rule of thumb and the 480-GPU-hour figure; v2 carries the domain-adaptation experiments, the cross-model table and the exact-Shapley check. Neither contains the other's numbers.
- **Figure read directly**: `https://arxiv.org/html/1904.02868v2/ukb.png` (v2 Fig. 3) for the removal curves, which appear nowhere in the text. The v1 HTML failed to render its Figs. 1-3 at all. One panel there is labelled "Fraction of train data removed (%)" but its axis runs 250-1,000, which are counts — do not read percentages off it.
- **Rule-0 catch**: v2's text states one cross-model average as "50.52", evidently a mis-typed 0.5052; the table's own mean is 0.518. Use the table.
- **Code read**: https://github.com/amiratag/DataShapley — `DShap.py` (`run`, `one_iteration`, `_tmc_shap`, `_g_shap`, `_tol_mean_score`, `restart_model`), `shap_utils.py` (`error`)
