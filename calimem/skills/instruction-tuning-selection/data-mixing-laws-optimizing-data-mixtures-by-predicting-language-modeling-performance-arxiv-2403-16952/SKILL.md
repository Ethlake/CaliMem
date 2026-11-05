# Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance

## One-line decision
Read this for two free findings — domain-to-domain effects are sparse, and mixture *rankings do not survive a change of model size or step count* — but do not attempt to fit the law unless you have pretraining-scale compute: one fitting sample is a 30B-token pretraining run, and the published pipeline used about a hundred of them.

## Skill metadata
- **Skill type**: predictive mixture optimisation — fit a loss law over domain proportions, then minimise it offline
- **Paper kind**: operational-method (a fitted functional form plus a pipeline), whose transferable content is empirical-study
- **Actionability**: low for the mechanism — its unit of measurement is a pretraining run and its observable is validation loss, which the paper never connects to any benchmark; two side findings are directly usable and cost nothing
- **Evidence quality**: full_paper

## Goal
Predict the validation loss of a target-size model on an unseen training mixture by fitting `L = f(r)` over mixture proportions, so the optimal mixture can be searched offline instead of trained.

## Problem signature
- Modality: **pretraining** token streams partitioned into domains. Not instruction pairs. There is no notion of a row, an instruction, or a response anywhere in this paper.
- Data state: a pool already partitioned into `M` labelled domains. The paper takes the partition as given and names it a limitation (App. B: "The concept of domains is not well-defined").
- Scale regime: fitting models **70M / 160M / 305M / 410M** trained for **30B tokens** each; target model **1B trained for 100B tokens**, from scratch or continually pretrained from a Pythia checkpoint. Fits were run at M = 2, 3 and 5 — no experiment exceeds five training domains.
- Corpora and evaluation: the Pile (5 coarse-grained domains, decomposed into 22 fine-grained) and RedPajama. **The observable is validation loss or perplexity throughout; the paper reports no downstream task evaluation of any kind.**
- Selection budget: **none**. The action is a proportion vector over domains at a fixed total token count, not a subset of rows.

## Use when
- You are about to import a published mixture weight vector fitted at a different model size or step count. App. C is the reason not to, and it is a one-sentence, zero-cost gate.
- You want a published reason to move one quota at a time, plus the shape that sweep should have. Fig. 4 fits `t_ij` (the interaction between training domain `j` and validation domain `i`) over 5 Pile domains and finds "a highly sparse pattern where most of the domains have little relationship to each other and the validation performance of a domain is dominated by training data of the same domain"; and under Eq. 7 the loss is exponential in each `r_j`, so a single-domain sweep is smooth and does not reverse.
- You are writing up why a mixture optimiser was *not* run. This is the cleanest published statement of what fitting one costs.

## Do not use when
- You want to fit the law without pretraining-scale compute. Every affordable reduction destroys it.
- Your objective is a benchmark score. **This paper reports no downstream task evaluation of any kind**; every reported result is validation loss or perplexity.
- You want an SFT result. This is pretraining from random initialisation or continual pretraining, 100B tokens, full-parameter.
- You are tempted to fit the law on benchmark scores instead of losses. It is fitted on a smooth loss with mean absolute errors of 0.003-0.03 against a random-guess baseline of 0.0768-0.8895. An accuracy metric with no measured null band has no error budget to fit inside.

## Required inputs
- **domain-labelled training data**, with enough tokens per domain that the maximum feasible proportion `r_max,i = D_i / D_target` is known (Alg. 2 input).
- **a validation set.** Either its domain composition `s_1..K` is known (explicit aggregation, Eq. 8) or it is not, in which case the `s_i` become learnable parameters (implicit aggregation).
- **N trained models per mixture per size.** This is the input that closes the method for anyone without a training cluster.
- **a fitting routine**: Huber loss minimised with LBFGS over a grid of parameter initialisations, plus an AdaBoost Regressor wrapped around the mixture-law fit "to stabilize the predictions".

## Optional inputs
- **a smaller model ladder plus a shorter step budget**, if you intend to nest the scaling laws rather than train at target size directly.
- **a published proportion vector** to test rather than derive, in which case only the App. C veto and the sparsity prior are needed and no training happens at all.

## Outputs
- **a fitted loss law** `L_i(r_1..M) = c_i + k_i exp(sum_j t_ij r_j)`, with `M+2` coefficients per validation domain.
- **an optimised proportion vector** over the domains, minimising the aggregated predicted loss at the target size and step count.
- **the `t_ij` interaction matrix**, which is itself the diagnostic: which training domain moves which validation domain.

## Assumptions and prerequisites
- Domains are given and fixed. The paper does not derive them and flags the concept as ill-defined.
- Loss is the objective. Nothing here establishes that a loss improvement implies a task improvement.
- Proportions are **token** proportions at a fixed total token count, so both the fit and the solve need token counts, not row counts.
- The result is specific to one model size and one step count; App. C is the paper's own measurement that it does not transfer across either.

## Procedure
1. **Enumerate candidate mixtures**
   Action: Alg. 2 — start from each domain's maximum feasible proportion and repeatedly halve, so losses rather than proportions are evenly spaced.
   Why: even spacing in loss is what makes the fitting points informative.
   Note: down-sample the candidates that zero out a domain, which otherwise dominate the enumeration.
2. **Pick the fitting set**
   Action: sample 40 candidate mixtures, train the smallest model on each, then resample groups of 20 and keep the group with the lowest prediction error over all 40 samples.
   Why: the fitting set is itself chosen empirically, not by design.
   Note: this selection step alone consumed 40 runs to choose 20, and it is the step most often skipped when the pipeline is imitated cheaply.
3. **Train the ladder**
   Action: for each of the `N = 20` chosen mixtures and each model size in {70M, 160M, 305M, 410M}, train for `S_0 = 30k` steps at 1M tokens per step.
   Why: the ladder is what lets the law be extrapolated to a size and step count nobody trained.
   Note: this is the step whose cost is the method — see Implementation notes.
4. **Nest the scaling laws**
   Action: fit `L(S) = E_1 + B/S` per mixture per size and extrapolate to the target step count; then fit `L(N) = E_2 + A/N` across the sizes and extrapolate to the target size.
   Why: it decomposes an intractable joint fit into two stable one-variable fits.
   Note: the full two-variable Chinchilla form was *not* fitted — the authors found it "practically unstable to fit such many parameters simultaneously".
5. **Fit the mixing law and minimise**
   Action: fit `L_i(r_1..M) = c_i + k_i exp(sum_j t_ij r_j)` on the extrapolated losses, aggregate over validation domains with Eq. 8, and minimise over `r`.
   Why: this is the object the whole pipeline exists to produce.
   Note: predictions came out systematically *below* the actual losses, which the authors attribute to underestimation in both nested laws compounding.
6. **Use the parts that survive without fitting**
   Action: read off the sparsity prior and design single-quota arms; apply App. C as a veto on any borrowed weight vector; if a quota sweep is run at two or three levels, check the result against the exponential shape rather than against "the number went up".
   Why: none of this requires fitting anything, and it is what remains when steps 1-5 are out of budget.
   Note: this is a prior and a gate, not a substitute for the method — it produces no weight vector.

## Parameters to set
- **functional form** — Role: the shape being fitted, and with it the degrees of freedom. How to set: use the adopted form `L_i(r) = c_i + k_i exp(sum_j t_ij r_j)` (Eq. 7, candidate M4), which costs `M + 2` coefficients per validation domain and `O(M x K)` in total under implicit aggregation. Default/range: chosen over M1 (`c_i + sum_j k_ij exp(t_ij r_j)`), which fits comparably but needs `2M+1`; M2 and M3 were rejected on error; power laws were rejected a priori for blowing up as a proportion approaches 0. Effect: the coefficient count is what makes a large domain count unfittable on few runs.
- **K, number of implicit validation domains** — Role: how the validation set is decomposed when its composition is unknown. How to set: larger than the true number. Default/range: 30, untuned. Effect: any K at or above the oracle beats explicit aggregation, and error stays flat well beyond it.
- **N, number of fitting mixtures** — Role: how many points the mixing law is fitted through. How to set: the paper set it "according to our affordable budget", not by any principle. Default/range: 20, selected from 40. Effect: it multiplies the entire ladder cost linearly.
- **S_0, fitting steps** — Role: length of each fitting run. Default/range: 30k steps of 1M tokens = 30B tokens per run. Effect: the step law is extrapolated from within this window, so shortening it lengthens the extrapolation.
- **training hyperparameters** — Role: held fixed so mixture is the only variable. Default/range: Pythia architectures, batch 1M tokens, max LR 1e-4, 2,000-step warmup, cosine decay to 0.1x at the final step, sequence length 4,096 (2,048 for continual pretraining). Effect: changing any of them invalidates the fitted coefficients.

## Validation checks
- If you sweep one domain's quota at two or three levels, check the curve is monotone and non-reversing in that quota. Eq. 7 is exponential in each `r_j`, so a reversal within a single domain's sweep is evidence of noise, not of an interior optimum.
- If you find an interior optimum, it must come from *aggregating* across objectives — Eq. 8 is where non-monotonicity enters, not Eq. 7. An interior optimum on a single objective from a single domain's quota contradicts the fitted form.
- Before importing any published per-domain weight vector, state its model size and token budget, then apply App. C: rankings held only about half their order across a 6x size change.
- Record training tokens per arm. This paper's entire independent variable is a token proportion; a row-quota change that also moves tokens is not the same experiment.

## Failure modes
- **Fitting a many-parameter law to a handful of noisy points.** The most likely misuse. It produces a mixture vector that looks principled and is unconstrained by the data.
- **Reading a loss result as an accuracy result, or substituting accuracies for `L`.** The optimised mixture reaches the default's loss in 73% of the steps; the paper never reports what that does to any task. The law is fitted on a smooth negative log-likelihood with errors around 0.01, not on accuracies with an unmeasured noise floor.
- **Borrowing a pretraining mixture wholesale.** The RedPajama optimum is a proportion vector over web/books/code/arXiv-style pretraining domains for a from-scratch model. There is no mapping onto instruction sources.
- **Assuming small-scale mixture experiments transfer.** App. C exists to refute this, and §4.1's footnote repeats it: "the optimal mixture at experimented scales can be suboptimal at the target scale."
- **Treating the sample-requirement figure as a guarantee.** It shows the requirement is sub-quadratic in M and nothing more; it gives no number, and the authors explicitly decline to give one.
- **Nested error accumulation.** A three-stage extrapolation has three error sources, and the paper reports them compounding in one direction.

## Adaptation notes for instruction data selection
- **Read this as a cost gate, not a method.** Its value on an instruction pool is that it prices the honest version of "just optimise the mixture", which ends the conversation cleanly rather than inviting a cheap imitation.
- **The sparsity finding is the one that changes what you do.** If validation loss on a domain is dominated by training data of the *same* domain, a quota move should be designed as "cut source X, feed objective Y" with the others predicted flat. Note the counter-evidence in the same figure — dialogue data helped internet text, symbolic data conflicted with prose — so cross-source effects are real but the exception.
- **App. C is the strongest published argument against copying fitted weights.** Half the ordering was lost over a 6x model-size change; an instruction-tuning setting also changes the training objective, not only the size.
- **Prefer a coarse domain grouping to a fine one.** Nothing here was fitted above five domains, and the coefficient count grows with M, so a nineteen-way source split is beyond anything measured.
- **Token versus row proportions is this paper's independent variable.** Proportions are token shares at a fixed total, so a row-quota vector and a token-proportion vector are different objects on a pool with a wide per-source length spread. Convert to token shares before comparing against any published vector.
- **Multi-turn, refusal and multilingual data have no analogue here.** Its domains are GitHub, Pile-CC, Books3, ArXiv, Wikipedia and StackExchange; nothing in it speaks to data that no evaluation measures.
- **If the mixture axis is run at all, run it as a two- or three-point sweep of one quota, not as an optimisation.** That is affordable, produces the monotone shape this paper predicts, and gives the shape something to test. An optimiser produces one point with no shape and no control.

## Implementation notes
- **The unit of cost is a pretraining run.** One fitting sample — a 70M model for 30B tokens — took "around 3.5 hours ... on 8 A100 GPUs" = **28 A100-hours**; the larger sizes are 8 / 16 / 21 hours on 8 GPUs = 64 / 128 / 168 A100-hours.
- **Cost scales as `N` mixtures times the full ladder.** One per-mixture ladder is 3.5+8+16+21 = 48.5 h x 8 GPUs = **388 A100-hours**, multiplied by N, plus the exploratory runs spent choosing the fitting set (40 at the smallest size to select 20).
- **The algebra is free; the observable is not.** Parameter estimation is LBFGS on CPU and the minimisation over the simplex takes seconds — every unit of cost is in producing the losses. The paper's own relative accounting: overhead against the target run is `N · S_0 · sum(N_i) / (S_target · N_target)`, which with `N = 20` and a 1/100-1/1000 scaling-law saving is "an extra 1/5 to 1/50 training computation" — a fraction of a pretraining run, which is cheap for a lab and unreachable otherwise.
- **Degrees of freedom scale with the partition.** `M+2` coefficients per validation domain, `O(M x K)` in total under implicit aggregation. A nineteen-domain fit at the default K is hundreds of parameters, which cannot be constrained by a handful of runs and leaves no held-out set.
- **Using the surviving parts costs zero.** The sparsity prior and the App. C veto are read, not computed.

## Evidence from the paper
- The functional form was selected empirically among four candidates: the adopted M4 matches the best competitor's error with `M+2` coefficients instead of `2M+1`, and power laws were ruled out a priori for blowing up as a proportion approaches zero.
- **The nested extrapolation works.** The step law fitted within 30k steps predicts 100k steps at MAE 0.02; the size law fitted on three sizes predicts the fourth at MAE 0.003. Extended checks predict 6.25x further in steps and 72.5x further in size.
- **The headline end-task result is a training-speed result on loss.** At 1B on 100B RedPajama tokens the optimised mixture reaches the default mixture's final Pile validation loss in **0.73** of the steps; the companion claim that the default needs 48% more steps to match is itself an extrapolation of the step law, not a measured run.
- **Mixture rankings do not survive a change of scale.** Over 20 sample mixtures the longest common subsequence of the performance partial orders is 10 across model sizes and 11 across step counts — "a mixture is better at small scales but does not always perform better at large scales." This is the paper measuring its own transferability and reporting that it fails.
- **Domain interactions are sparse.** The normalised `t_ij` matrix over 5 Pile domains is "highly sparse", with validation loss on a domain dominated by training data of the same domain; the named exceptions are dialogue helping internet text and symbolic data conflicting with prose.
- The number of fitting samples needed does not grow quadratically with M, attributed to that sparsity plus regularisation — but the paper declines to state a required sample count for any M, because "concluding the exact number of samples required can be challenging due to the differences among training data".
- Continual pretraining behaves the same way: with the two-domain form the law "accurately finds the critical mixture proportion that maintains model performance on the original domain".

## Source paper
- **Title**: Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance
- **Year**: 2025 (v2, 20 Mar 2025; v1 25 Mar 2024)
- **Venue**: ICLR 2025 (arXiv comment: "accepted by ICLR2025, camera ready version")
- **Paper ID**: arxiv-2403.16952v2
- **URL**: https://arxiv.org/abs/2403.16952
- **Full text read**: https://arxiv.org/html/2403.16952 (LaTeXML full text, incl. Appendices A-G)
- **Code released by authors**: https://github.com/yegcjs/mixinglaws
- **Not recoverable from the HTML**: Figures 2, 3, 5-22 are plots and heatmaps with no numeric tables and no alt text. The absolute losses of the optimised versus default mixture (Fig. 8), the DoGE/DoReMi comparison (Figs. 9, 20), the optimised proportions (Fig. 21), the `t_ij` heatmap (Fig. 4) and the sample-count curves (Fig. 6) are quoted only where the prose states a value.
- **Companion card**: `data-mixing-optimization-for-supervised-fine-tuning-of-large-language-models-arxiv-2508-11953` — the SFT-shaped version of this idea, with a `4K+1`-run fit cost and a published token-share weight vector.
