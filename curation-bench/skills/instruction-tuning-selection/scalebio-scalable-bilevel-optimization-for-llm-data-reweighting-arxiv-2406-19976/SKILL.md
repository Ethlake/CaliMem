# ScaleBiO: Scalable Bilevel Optimization for LLM Data Reweighting

## One-line decision
Use this when you want a *learned* rather than assumed source-mixture vector and you can afford a multi-hour full-parameter training loop holding two model copies — it is the only method here that scales bilevel optimisation to real LLM sizes — but read its structural findings first, because in every run it reported the learned weights collapsed onto about three sources and did not transfer across model families.

## Skill metadata
- **Skill type**: learned source-level mixture weighting by bilevel optimisation
- **Paper kind**: operational-method
- **Actionability**: low as a method — repeated full-parameter training with two model copies, plus a validation set that must match the target task distribution; medium as a source of structural findings about learned mixtures
- **Evidence quality**: full_paper

## Goal
Learn one scalar sampling weight per data source by solving a bilevel problem — outer variable = the source distribution `p`, inner variable = the model trained under `p` — then draw the training subset from the pool according to the learned weights.

## Problem signature
- Modality: text SFT rows tagged with a source. Both prompts and responses are used; `L₁` and `L₂` are both language-modelling losses over full sequences.
- Data state: `m` sources, a fixed reweighting subsample per source, and a validation set `D_val` drawn from the *target task* distribution.
- Scale regime: the headline setting selects **10,000 rows from a 4.2M-row portfolio over 18 sources (0.24%)**; the math setting selects 20,000 from 2.4M over 10 sources (0.83%). Nine of the 18 sources are deliberate distractors — multilingual translations of another source.
- Model sizes tested: GPT-2 124M (three toy experiments only, reporting weight trajectories rather than scores), DeepSeek-R1-Distill-Qwen-1.5B (appendix only), Llama-3-8B, Qwen-2-7B, Gemma-2-9B, GPT-NeoX-20B, Yi-34B, Llama-3-13B, Qwen-2.5-32B, Llama-3-70B. All runs are full-parameter; no LoRA anywhere in the method itself.
- Evaluation: MT-Bench (80 multi-turn questions, GPT-4o judge, 0–10) for instruction following; GSM8K and MATH accuracy for the math setting; AIME/AIMO pass@1 for the 1.5B appendix run.
- Model requirement: the target model itself, held in **two simultaneous copies** (`u` and `w`) plus an `m`-vector `λ`, updated by randomized block-coordinate descent so optimizer state is materialised for one block at a time.

## Use when
- You have compute to spare, have already exhausted cheap mixture work, and want a learned rather than assumed source distribution.
- You can construct a validation set that genuinely matches the distribution you are scored on.
- You want the paper's structural findings, which are the most portable part: learned source weights are near-degenerate and do not transfer across model families.

## Do not use when
- Your iteration budget is small. This is the correct default answer — the reweighting alone is order tens of training runs before any hyperparameter search.
- You cannot construct a validation set matching the target benchmarks. The learned weights are only as good as `D_val`, and the paper's own `D_val` was LLM-synthesised.
- You need per-example selection. ScaleBiO learns `m` scalars, one per source, and nothing finer.
- Your target model is not in one of the tested families. The paper's published weight vectors are family-specific and explicitly not reusable.

## Required inputs
- **pool**: the instruction rows, each tagged with a source.
- **source partition**: the `m` sources that the weight vector `λ ∈ R^m` indexes. The paper used m=18 and m=10.
- **reweighting subsample**: a fixed draw per source — **3,000 rows each** in the paper. The bilevel loop never sees the full pool.
- **`D_val`**: a validation set distributed like the tasks you are scored on. This is the outer objective and the single load-bearing input. The paper built it by prompting GPT-4 for **1,200 samples distributed like MT-Bench**, plus 600 more for hyperparameter tuning.
- **target model, two copies**: `u` and `w`, full-parameter, updated by randomized block coordinate descent. Not a proxy model and not a LoRA adapter.
- **compute**: 3 epochs of a three-gradient-per-step loop over the reweighting subsample, plus an eight-point learning-rate sweep.

## Optional inputs
- **deliberate distractor sources**, included specifically to test whether the method zeroes them — the paper's 18-source portfolio contains 9 such sources by design.
- **a within-family weight vector from a smaller model**, since weights learned at 8B transferred upward to 70B and improved on uniform.
- **a synthetic toy split** (two sources at a known training ratio and a different known validation ratio) for sanity-checking the `λ` update before any real spend.

## Outputs
- **`softmax(λ)`, one weight per source** — the actual artifact, and the thing to inspect before using it.
- **a sampled training set** drawn from the full pool in proportion to those weights.
- **a diagnostic on the source portfolio**: which sources the outer objective considers worth budget, and which it zeroes.

## Assumptions and prerequisites
- The right granularity for the decision is the source, not the example. Nothing finer is learnable here.
- `D_val` is a faithful stand-in for the evaluation. Weights are fitted to whatever distribution you put in it, and the paper only ever fits a single coherent target (MT-Bench-like, or math).
- Two full-parameter copies of the target model fit in memory alongside one block's optimizer state; the paper claims "the same space complexity as full parameter fine-tuning".
- The inner problem can be tracked well enough by the `u` copy that no Hessian or implicit differentiation is needed.

## Procedure
1. **Build `D_val`**
   Action: Assemble a validation set distributed like the target task. The paper prompted GPT-4 to synthesise 1,200 MT-Bench-distributed samples plus 600 for hyperparameter tuning.
   Why: `D_val` is the outer objective. Everything the method learns is learned from it.
   Note: Where an LLM is unavailable for synthesis, the substitute is the train/dev splits of the target benchmarks, held out of the pool. If no such splits are reachable, this method has no objective and cannot be run at all.
2. **Subsample the pool for reweighting**
   Action: Draw a fixed number of rows per source — 3,000 in the paper — rather than using the full pool.
   Why: The bilevel loop's cost scales with this subsample, not with the pool, which is what makes it tractable.
   Note: The subsample size per source is a parameter the paper never varies; it fixes the effective sample size behind each learned scalar.
3. **Parameterise the weights**
   Action: Set `p_i = softmax(λ)_i` with `λ ∈ R^m`, so weights stay non-negative and normalised. Inner loss `L_trn(w) = Σ_i (p_i / n_i) Σ_j L(w, a_j^i)`; outer loss `L_val(w)`.
   Why: The softmax makes the outer variable unconstrained and differentiable, which is what lets `λ` be trained by gradient descent alongside the model.
   Note: The `1/n_i` normalisation means `p_i` is a *sampling* weight, not a row count — a source with few rows and high weight gets its rows repeated.
4. **Run Algorithm 1**
   Action: Per step, sample two block indices `j_k, r_k` and minibatches from `D_trn` and `D_val`, then `u ← u − α·η_u ∇_{j_k} L₂(λ,u; D_trn)`; `w ← w − η_w (∇_{r_k} L₁(λ,w; D_val) + α ∇_{r_k} L₂(λ,w; D_trn))`; `λ ← λ − η_λ (∇L₁(λ,w; D_val) + α(∇L₂(λ,w; D_trn) − ∇L₂(λ,u; D_trn)))`. Run for **3 epochs** over the reweighting subsample.
   Why: The `u` copy exists only to estimate the inner optimum, and that is what removes the need for Hessians — the reason this scales where other bilevel methods run out of memory.
   Note: Each step computes three gradients, so budget roughly 3× a plain training pass over the same rows.
5. **Sample the training set and fine-tune**
   Action: Draw the target number of rows from the full pool in proportion to `softmax(λ)`, then fine-tune normally — 1 epoch, lr `8e-6`, global batch 64, bf16.
   Why: The learned weights are a sampling distribution over the whole pool, even though they were fitted on a small per-source subsample.
   Note: A degenerate `λ` turns this draw into a near-single-source dataset, which also changes the token budget several-fold when sources differ in length.
6. **Inspect `λ` before you use it**
   Action: Print `softmax(λ)` and look at the top-3 mass.
   Why: In every reported run the mass collapsed onto about three sources.
   Note: If that happens, the learned weights *are* a three-source selection, and should be compared against hand-picking those three sources directly — which costs nothing.

## Parameters to set
- **α (penalty)** — Role: how strongly the inner-optimality constraint is enforced; the bilevel and minimax problems coincide as `α → ∞`. How to set: scale it up with model size. Default/range: **10** at 124M, **100** in the large-scale runs. Effect: too small and the inner problem is not actually solved at the reported `λ`.
- **η_λ (weight learning rate)** — Role: how fast the mixture moves. How to set: leave at the paper's value. Default/range: `1e-2` at both scales. Effect: this is the rate at which weights collapse toward their degenerate optimum.
- **η_u = η_w (model learning rates, tied)** — Role: inner-loop optimisation. How to set: search. Default/range: `1e-5` at 124M; searched over an eight-point grid `{1e-6 … 1e-5}` at large scale. Effect: an eight-point sweep on top of an already-expensive loop is the real cost of this parameter.
- **rows per source, and epochs of reweighting** — Role: the effective sample size behind each learned scalar, and how long `λ` is trained. How to set: fixed and equal across sources. Default/range: 3,000 rows per source, 3 epochs. Effect: neither is varied or ablated in the paper, and together they cap how finely `λ` can be estimated.
- **final fine-tune** — Role: the run that actually produces the model. How to set: standard SFT on the sampled rows. Default/range: 1 epoch, lr `8e-6`, global batch 64, bf16. Effect: separate from the reweighting loop and not part of the learned quantity.

## Validation checks
- **Before spending anything, confirm you can build `D_val`.** Without it the method has no outer objective and cannot be run.
- **After reweighting, print `softmax(λ)`.** If the top three sources hold more than 0.9 of the mass, as in every run the paper reports, stop and run the far cheaper arm instead: select from just those three sources and compare.
- **Sanity check the algorithm on the paper's own toy setup first.** A 1:1 training mix of two sources with a 6:4 validation mix should recover approximately 6:4 weights. That check runs in minutes on a small model with a synthetic split and catches a broken `λ` update before any real spend.
- **Check that any distractor sources you planted were actually zeroed** — they were not, on one of the six models tested — and confirm any win clears your measurement noise floor, which the paper's own smallest-model result would not have.

## Failure modes
- **`D_val` is the whole method.** Weights are fitted to whatever distribution you put in it. The paper only ever fits a single coherent target; fitting one `λ` to several conflicting objectives at once is untested.
- **Degenerate weights.** Concentrating almost all the mass on one source turns the final draw into a single-source dataset. Where sources differ several-fold in length, that also silently changes the token budget.
- **Family-specific weights.** The published `λ` vectors cannot be reused across model families — the paper's own conclusion is that "model-dependent reweighting [is] the only choice". There is no shortcut that skips the optimisation.
- **A learned weighting is not a guaranteed distractor filter.** Nine of eighteen sources were deliberately irrelevant; on five of six models they stayed out of the top-3, and on the sixth the entire top-3 was distractors.
- **Pool size is never varied.** The paper varies model size, not pool size, so there is no evidence about how the method behaves as the pool grows.
- **The safety objective drifts, and the headline metric is a judge.** The limitations section warns that optimising sampling weights on a single loss "may lead models to neglect other aspects", and the instruction-following deltas are GPT-4o judgements rather than accuracies, unverifiable without the same judge.

## Adaptation notes for instruction data selection
- **The nearest affordable substitute is a direct search over source-group proportions.** ScaleBiO's whole contribution is `m` scalars; with sources collapsed into a handful of skill groups, a coarse simplex sweep over those scalars is directly searchable using benchmark scores as the objective instead of a fitted validation loss. That substitute is cheaper, uses the real metric, and gives up only the fine granularity of `m`.
- **Its distractor design is the transferable idea.** Half the source portfolio was included specifically to see whether the method would zero it. Any pool with a large share of content that no target benchmark measures has the same structure, and planting the test is free.
- **Drop off-target sources before reweighting rather than hoping `λ` zeroes them.** It shrinks `m`, makes the outer problem easier for free, and removes the one failure mode the paper actually observed.
- **Weights are sampling weights, not row counts** — under a fixed row budget a high weight on a small source means repetition rather than coverage, so check realized row-per-source counts and not just `λ`.
- **Adapting Algorithm 1 to LoRA is untested.** The paper never uses LoRA in the reweighting loop — only its LESS baseline does. Two adapter copies over one frozen base is a plausible reduction and would be your own modification, not the paper's, so it cannot inherit any of its results.
- **Within a family, weights transfer upward**, which is the one legitimate way to amortise the cost: weights fitted on a smaller model of the same family improved a much larger one over uniform.

## Implementation notes
- **Scaling rule for the reweighting loop.** Cost is `m × rows_per_source × epochs` row-passes, each costing about **three gradients** (`∇L₂(λ,u)`, `∇L₁(λ,w)`, `∇L₂(λ,w)`) rather than one — so roughly 3× a plain training pass over the reweighting subsample, which itself is far smaller than the pool. In practice that lands at order tens of times one ordinary fine-tuning run, *before* the eight-point learning-rate sweep.
- **The pool size does not enter the loop.** Only the per-source subsample does; the full pool is touched once, at the final sampling step. This is the property that makes the method usable on multi-million-row portfolios.
- **Memory is not the constraint.** Two bf16 copies of the target model plus one block's optimizer state; block-coordinate descent materialises optimizer state for one block at a time, and the paper claims the same space complexity as full-parameter fine-tuning. Gradients still flow through the whole model even though only one block is stepped.
- **The paper's own reported compute is ~6,000 GPU-hours on 8×H100 80GB** across all reported experiments. Building `D_val` from benchmark train/dev splits, by contrast, costs minutes — if those splits are reachable at all.

## Evidence from the paper
- ScaleBiO beat uniform sampling and both per-example baselines (LESS, RHO-LOSS) on MT-Bench across three 7–9B base models, and on GSM8K and MATH across the same three in a separate math setting, with the ordering preserved at a much larger base too.
- The scalability claim is the paper's real contribution and it is demonstrated by exclusion: the competing bilevel implementation ran out of memory on every large model, and both per-example baselines ran out of memory at 32B, where ScaleBiO still ran.
- **The learned weights are near-degenerate in every reported run.** Top-3 source weights summed to roughly 0.96–0.99, with single sources reaching 0.945 and 0.986 of the total mass. A learned mixture, in practice, is a three-source selection.
- **Weights are stable within a model family and vary sharply across families.** Two models of the same family put identical weight on the same top source; different families disagreed completely. The paper's conclusion is that "model-dependent reweighting [is] the only choice", which means its published weight vectors are not reusable.
- **Weights do transfer upward within a family**: those fitted at 8B, applied to a 70B model of the same family, beat uniform.
- **The distractor test is the most transferable single result.** Nine of eighteen sources were deliberately irrelevant multilingual translations; the method kept them out of the top-3 on five of six models and failed on the sixth, whose entire top-3 was distractors.
- **The one result near small-model scale is inside noise and the paper says so.** It runs at a 50% selection ratio on benchmarks of 30, 30 and 10 questions; the best margin is two questions out of thirty, and under self-consistency decoding the gap closes to about one question, which the paper itself calls "comparable to the baselines".

## Source paper
- **Title**: ScaleBiO: Scalable Bilevel Optimization for LLM Data Reweighting
- **Year**: 2024 (v1 28 Jun 2024; v2 25 May 2025)
- **Venue**: ACL 2025
- **Paper ID**: arxiv-2406.19976
- **URL**: https://arxiv.org/abs/2406.19976
- **Full text read**: https://arxiv.org/html/2406.19976v2 — Sections 3–5, Algorithm 1, Tables 2–10, Appendices A.1, A.2, B.1, B.2
