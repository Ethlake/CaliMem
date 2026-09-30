# Data Mixing Optimization for Supervised Fine-Tuning of Large Language Models

## One-line decision
Take the fitted weight vector this paper already published for the Tülu-3 collection (Table 9) as a free mixture prior, and run its fitting procedure only if you can spare `4K+1` training runs — 13 for three domains, 25 for six skill groups, 77 for a nineteen-source partition.

## Skill metadata
- **Skill type**: fitted per-domain loss law over token proportions, minimised over the simplex; plus a published weight vector that can be adopted with no training at all
- **Paper kind**: operational-method
- **Actionability**: high through Procedure step 0, which reuses the already-fitted weights; the fit itself is affordable only where `4K+1` training runs are
- **Evidence quality**: full_paper

## Goal
Choose per-domain **token** proportions for a fixed token budget by fitting, per domain, a five-parameter loss law that combines a fine-tuning power law with a transfer term for data from *other* domains, then minimising the summed predicted validation loss over the simplex.

## Problem signature
- Modality: text SFT rows grouped into K provenance/skill domains.
- Data state: a pool with domain labels and a held-out validation set **per domain**. The validation sets are load-bearing — see Failure modes.
- Scale regime: models Qwen2.5-0.5B, Qwen2.5-1.5B, Llama3.2-3B, Llama3.1-8B, Qwen2.5-32B, Llama3.1-70B; token budgets 5M / 20M / 200M; K = 3 (IF/math/code) and K = 6 (Tülu-3 skill groups). **There is no subset-selection ratio anywhere in this paper** — it reweights at a fixed token budget and repeat-samples when a domain's target exceeds what exists.
- Evaluation: per-domain token-level PPL on held-out validation for the three-domain setting; LM-Eval-Harness AGIEval, IFEval prompt-loose, MMLU 0-shot, GSM8K 8-shot CoT, HumanEval pass@1 and a safety average of ToxiGen and TruthfulQA-mc1 for the collection-reweighting setting. Every Tülu-3 result, including the published weight vector, is at 8B, 32B or 70B — **the vector was never validated below 8B**, while the three-domain PPL results reach 0.5B and 1.5B.
- Model requirement: the target model, trained repeatedly (`4K+1` times).

## Use when
- You want a starting mixture over the six Tülu-3 skill groups and will accept weights fitted on a 70B model as a prior.
- You want a quantified statement that the shipped Tülu-3 mixture is badly balanced: 57.77% of its tokens are math, 2.05% are precise IF.
- You are choosing between equal weights and original weights and want a third option that beat both on downstream average at 8B.
- You can afford roughly `4K+1` training runs *and* have per-domain validation sets that match what you will be scored on.

## Do not use when
- You have fewer than ~25 spare training runs and cannot use the published vector as-is. The fit is not affordable below that.
- Your objective is a downstream benchmark score and you have no in-distribution validation set: the paper's own Orca experiment shows the two decouple.
- Hitting a target weight would require *repeating* rows. Repetition is what broke IFEval in the paper's own Table 4.

## Required inputs
- **pool**: the instruction rows, with a source label. Response text is needed too — the fitted loss is over the full prompt-plus-completion sequence.
- **domain partition**: a map from each source to one of the paper's six Tülu-3 skill groups (general, knowledge recall, math, code, precise IF, safety). Step 0 is undefined without it.
- **tokenizer**: weights are token fractions `w_i = N_i/N`, so every step needs per-row token counts, not row counts.
- **budget `N0`**: the target budget **in tokens**. Fitted weights are budget-dependent, so this is an input to the solve, not an afterthought.
- **per-domain validation sets** (steps 1-3 only): one held-out set per domain, matched to what you will actually be scored on.
- **target model + `4K+1` training runs** (steps 1-3 only): the model you intend to ship, retrained once per perturbation.

## Optional inputs
- **the published weight vector** (step 0 only): Table 9's Tülu-3 token shares, already transcribed into the Procedure — nothing external is fetched.
- **γ_i, per-domain priorities**, if the objective is targeted rather than uniform across domains.
- **a target-domain validation set alone**, for the targeted case study's shape: fit against only the distribution you care about.

## Outputs
- **five fitted parameters per domain** — `C_i, k_i, α_i, β_i, E_i` — describing how that domain's loss responds to its own tokens and to transfer from the rest.
- **a token-share weight vector** at the given budget, re-solved whenever the budget changes.
- **a row-level sample** that realises those token shares, obtained by dividing each group's target token share by its mean token length.

## Assumptions and prerequisites
- Weights are token fractions throughout, so per-row token counts are needed at every step; row fractions are a different object.
- Optimal weights are budget-dependent, so a vector solved at one token budget is a prior at another, not a solution.
- The objective is summed per-domain validation loss, so the validation sets must match the distribution you will be scored on.
- The objective is convex over the simplex (Appendix B), so SLSQP from a uniform start suffices.

## Procedure
0. **Adopt the published weights (no training).**
   Action: Table 9 gives, for the Tülu-3 collection under Llama-3.1-70B, original versus fitted **token** shares: general 16.42 → 19.26, knowledge recall 5.77 → 16.92, math 57.77 → **12.81**, code 13.33 → 10.10, precise IF 2.05 → **15.63**, safety 4.65 → 25.25. Apply it by (a) mapping sources to those six groups, (b) computing each group's mean token length over the pool, (c) converting target token shares to row counts, `rows_g ∝ w_g / mean_tokens_g`, and (d) sampling that many rows per group.
   Why: the expensive half of the method has already been paid for this collection, and the vector is directly reusable.
   Note: zero the weight of any group your evaluation does not score, then renormalise — the fit optimises equal-weighted domain loss, so it will spend heavily on a group nothing measures (safety at 25.25% here).
1. **Perturbation runs (the expensive half).**
   Action: fix a per-domain sample size `n` (the paper used 660,000 tokens), so `N = K·n << N0`. Train once on the equal mixture. Then, for each domain `i` and each ratio `r ∈ {1/3, 1/2, 2, 3}`, rescale *only* domain `i` to `r·n` tokens, hold the rest at `n`, retrain, and record per-domain held-out loss. Total: `4K+1` runs.
   Why: each domain's five fitted points must straddle the target budget or the power law is extrapolating.
   Note: each run is 3 epochs, keeping the lowest-validation-loss checkpoint. K is the cost decision — see Implementation notes.
2. **Fit five parameters per domain.**
   Action: fit `L̃ = C_i·(N_i + k_i·|N − N_i|^α_i)^(−β_i) + E_i` to the five points `(N_i^(t), L_i^(t))`, minimising Huber residuals (`δ = 0.001`) under a trust-region method with the nonlinear constraint `k_i·|N − N_i|^α_i ≤ |N − N_i|`.
   Why: the constraint encodes that transferred data cannot exceed the real data it came from.
   Note: `scipy.optimize.minimize(method='trust-constr')` does this on CPU in seconds; the runs, not the fit, are the cost.
3. **Solve for weights at the real budget `N0`.**
   Action: minimise `Σ_i [C_i(w_i·N0 + k_i(N0 − w_i·N0)^α_i)^(−β_i) + E_i]` with SLSQP subject to `0 ≤ w_i ≤ 1`, `Σ w_i = 1`.
   Why: the objective is proved convex, so a uniform start suffices and no restarts are needed.
   Note: re-solve per budget. The paper's central claim is that optimal weights are budget-dependent.
4. **Sample rows to hit the token weights, never row counts.**
   Action: convert each `w_i` to a row count through that domain's mean token length, then sample.
   Why: `w_i = N_i/N` is defined in tokens throughout.
   Note: if the sampler wants to repeat rows to reach a weight, the conversion is wrong or the domain is too small — and repetition is the paper's own named failure.

## Parameters to set
- **K (number of domains)** — Role: sets the fitting cost at `4K+1` runs. How to set: coarsen the partition until the run count is affordable. Default/range: K=3 (IF/math/code) and K=6 (Tülu-3 skills) in the paper. Effect: cost is linear in K, so K=19 raw sources costs 77 runs.
- **n (unit sample size)** — Role: the per-domain token count in the perturbation runs. How to set: large enough that the five fitted points are not noise. Default/range: 660,000 tokens per domain. Effect: too small and the fit is fitting noise.
- **perturbation ratios** — Role: the five points the law is fitted through. How to set: they must straddle the target budget. Default/range: {1/3, 1/2, 1, 2, 3}. Effect: if they do not straddle it, the power law is extrapolating rather than interpolating.
- **γ_i (domain priority)** — Role: turns the general-purpose objective `Σ L_i` into a targeted one, `Σ γ_i·L_i`. How to set: zero it for any domain the evaluation does not measure. Default/range: uniform in the main results. Effect: with uniform γ the solve spends budget on domains nothing scores.

## Validation checks
- Recompute the group **token** shares on your own pool and confirm they differ from the row shares. The paper measured 57.77% of Tülu-3 tokens as math; a pool whose token share is not far above its math *row* share has a token-counting bug, because the longest rows are usually the persona-math ones.
- After the step-0 conversion, no group may require more rows than exist. If the sampler wants to repeat, the conversion is wrong.
- Compare any step-0 arm against your own equal-size proportional draw, never against the paper's "original weights" row, which is an 8B number from a different setup.
- Check the fitted β ordering against your expectation before trusting the solve: the domain with the largest β is the one whose loss falls fastest as you feed it.

## Failure modes
- **Repetition overfits.** The paper's own diagnosis of its 6.3-point IFEval drop at 8B: it up-weighted precise IF, the collection did not hold enough of it, so it "repeatedly sample[d] precise IF data multiple times, which might lead models to overfit to this domain." This failure cannot bind when the target share of every domain is below what the pool holds.
- **Validation loss is the objective; benchmark score is not.** The Orca result is the paper's own negative control, and the published vector was optimised for per-domain PPL on *their* held-out sets.
- **A domain nothing measures can take the largest weight.** The fitted vector's single largest share is safety, at 25.25%, because the fit optimises equal-weighted domain loss. Zeroing that γ is mandatory whenever the evaluation does not score it.
- **Token weights read as row weights.** The whole method is defined in tokens. Applying Table 9 as row fractions puts 12.81% of *rows* into math when the intent was 12.81% of tokens — on a pool with a wide per-source length spread, a different mixture entirely.
- **The published vector is out of regime below 8B.** The method's own sub-2B evidence is PPL-only over three synthetic domains; the Tülu-3 weights were never validated at a small model size.

## Adaptation notes for instruction data selection
- **The mapping into the six skill groups is the first job and it is not automatic.** The paper filtered non-English rows out of the collection entirely, so its weights are defined over a pool with no multilingual share; a pool that has one needs an explicit decision about where that mass goes.
- **The direction the fitted vector points is: much less math, much more precise IF, more knowledge recall.** If your benchmark suite is dominated by knowledge and instruction-following rather than math, that trade is close to free; if math is where your headroom is, it is not.
- **Small models want more instruction-following data.** The paper's 0.5B/1.5B evidence says the IF deficit against the best mixture grows as the model shrinks, so a small student is the case where up-weighting IF matters most.
- **Zero the weight of anything your evaluation does not score, then renormalise.** This is a one-line edit to the published vector and it is the largest single misallocation it would otherwise cause.
- **Convert token shares to row counts through per-group mean length, never one-to-one.** This is the step where the method most often gets misapplied.
- **Repetition cannot bind at thin selection ratios.** If every domain's target share is below what the pool holds, the failure mode that cost IFEval 6.3 points does not apply — a reason to expect the published vector to behave better under selection than it did under reweighting, not worse.
- **Nothing here needs an LLM judge, a network call, or a released checkpoint.** It needs training runs, and that alone is what blocks the fit.

## Implementation notes
- **The zero-training path is minutes on CPU**: a group mapping, a mean token length per group, and one weighted sample. No forward passes.
- **The fit costs `4K+1` full training runs**, so cost is linear in the number of domains and the partition is the cost decision: K=3 → 13 runs, K=6 → 25 runs, K=19 → 77 runs.
- Each run trains 3 epochs over `K × n` tokens, so at the paper's `n = 660,000` and K=6 that is ~12M tokens per run — small individually, prohibitive in aggregate.
- **The parameter fit and the SLSQP solve take seconds on CPU.** All of the cost is in the runs; none of it is in the mathematics.
- Nothing in the pipeline needs an external service, a judge, or a downloaded checkpoint — only the ability to retrain the target model `4K+1` times.

## Evidence from the paper
- Across four models and three token budgets, the fitted weights land within **0.66%** of the best per-domain loss found by a 21-point grid search, at `4K+1` runs instead of the grid.
- **Optimal weights are budget-dependent**, weight shifts slow as the budget grows, and no domain's weight collapses to zero (the "no domains left behind" proof). A vector solved at one budget is therefore a prior at another.
- On the Tülu-3 collection at 8B the fitted weights beat both the original and the equal-token mixtures on downstream average (50.4 versus 50.1 and 49.1) while IFEval fell. At 70B the average rose but IFEval fell 65.3 → 51.2; at 32B the fitted weights lost to equal-items.
- The paper's own diagnosis of that IFEval drop is repetition: it up-weighted precise IF beyond what the collection contained and repeat-sampled it.
- **Validation loss does not always track the benchmark.** On the Orca collection the fitted weights won on validation PPL at 70B and 32B while losing on downstream average at 8B; the conclusion drawn is that the validation set must match the test distribution.
- **Smaller models need more instruction-following data.** The per-domain PPL deficit against the best grid mixture at 200M tokens is monotone in model size — 0.212 (0.5B), 0.061 (1.5B), 0.054 (3B), 0.049 (8B) — and the fitted exponents agree, with β_IF (0.0510) above β_code (0.0439) and β_math (0.0430), i.e. scaling IF data reduces loss fastest and math the slowest.
- A targeted case study with a single in-domain validation set at a 10M-token budget chose **67.7% general data / 32.3% in-domain** and beat an all-in-domain set of the same size on both PPL and accuracy — an argument against selecting only benchmark-shaped rows.

## Source paper
- **Title**: Data Mixing Optimization for Supervised Fine-Tuning of Large Language Models
- **Year**: 2025 (submitted 16 Aug 2025)
- **Venue**: arXiv preprint; formatted for ICML
- **Paper ID**: arxiv-2508.11953
- **URL**: https://arxiv.org/abs/2508.11953
- **Full text read**: https://arxiv.org/html/2508.11953v1 — Sections 3-6, Algorithm 1, Tables 1-9, Appendices B-E
- **Companion card**: `data-mixing-laws-optimizing-data-mixtures-by-predicting-language-modeling-performance-arxiv-2403-16952` — the pretraining-scale version of the same idea, whose Appendix C is the argument against reusing any weight vector across model sizes.
