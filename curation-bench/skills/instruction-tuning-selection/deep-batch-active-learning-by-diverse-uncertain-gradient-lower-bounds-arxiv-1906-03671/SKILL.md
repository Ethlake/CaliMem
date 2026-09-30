# Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds

## One-line decision
Use this skill for its k-MEANS++ **seeding step** — a hyperparameter-free primitive that pulls a diverse batch of `k` points out of a cached embedding space in `k` sequential passes rather than an all-pairs computation; do not take its gradient embedding literally on a language model, because the label-space factor is vocabulary-sized and the rank-1 identity the released code depends on does not hold for sequences.

## Skill metadata
- **Skill type**: batch selection that combines uncertainty and diversity in one embedding, with no mixing weight
- **Paper kind**: operational-method (an algorithm plus a 231-experiment robustness study)
- **Actionability**: medium — the sampler is directly usable and is the cheapest honest implementation of an embedding-diversity selection step; the uncertainty half needs an untested adaptation with no paper number behind it
- **Evidence quality**: full_paper (v2; penalty matrices read directly off the rendered PNGs, see `## Source paper`)

## Goal
Select a batch of `B` unlabelled points that is simultaneously high-uncertainty and internally diverse, **without any hyperparameter trading the two off**, by representing each point as the last-layer loss gradient it would induce if its label were the model's own current prediction, and then seeding k-MEANS++ in that space.

## Problem signature
- Modality: `(x, y)` with `y` in a **finite label set** `[K]`. Multiclass classification only — image and tabular. No language model, no generation, no instruction following anywhere in the paper.
- Data state: pool-based active learning — an unlabelled pool `U`, an oracle that returns labels on request, and a label budget. The gradient embedding exists precisely because `y` is unknown at selection time.
- Model requirement: any network whose last layer is a `K x d` softmax head.
- Regime tested: `M = 100` initial random labels; batch size `B ∈ {100, 1000, 10000}`; `T` rounds until `n₀`, the smallest label count at which random selection reaches 99% of its final accuracy. Datasets SVHN, CIFAR10, MNIST and OpenML #6/#155/#156/#184; 231 experiments in total. **Pool sizes are never printed** — the only quantitative constraint stated is that the four OpenML sets have ≥10,000 samples — and pool size is never varied, so the paper makes no claim about what happens as `|U|` grows.
- Architectures tested: a two-layer ReLU MLP, an 18-layer ResNet, an 11-layer VGG. Penultimate width `d` = 256 (image MLP) and 1024 (OpenML MLP), not stated for ResNet/VGG; no parameter counts are printed. Adam to >99% training accuracy, lr 1e-3 (image) / 1e-4 (non-image), no LR schedule, no augmentation, retrained from scratch each round. Metric: test classification accuracy, aggregated as pairwise t-test win counts; no absolute accuracy appears anywhere in the text.

## Use when
- You need `k` diverse points from an embedding space you already hold and do not want to tune a diversity/quality weight. k-MEANS++ seeding has **no hyperparameters** beyond `k`, and its selection probability is exactly `D(x)² / Σ D(x)²` where `D(x)` is the distance to the nearest already-chosen point — magnitude and diversity fall out of one rule.
- You want a cheap stand-in for a pairwise submodular selector. Appendix G is the paper's own version of the argument: k-DPP sampling is `O(τ·(k² + kd))` with `τ = ⌊5k ln k⌋`, and **its implementation runs out of memory at `B` = 10,000** while k-MEANS++ does not.
- You want evidence that the sampler substitution is statistically free: Figure 1 shows k-MEANS++ and k-DPP curves "nearly perfectly overlap", Appendix G repeats that across seven dataset/architecture pairs, and Figure 2 shows k-MEANS++ batches are *both* more diverse and higher-magnitude than a k-DPP's.

## Do not use when
- Your batch is a large fraction of the pool and you were counting on the uncertainty term. BADGE's margin over random shrinks as the batch grows, and `B` = 10,000 — the largest regime tested — is where its advantage is thinnest.
- You need the gradient embedding literally, on a language model. The `(p − e_ŷ)` factor is vocabulary-sized and the sequence case is not rank-1 (`## Implementation notes`).
- You want an uncertainty-only or a diversity-only method and are choosing between them. That is the paper's actual finding — neither is safe alone: "uncertainty-based methods perform well only in small batch size regimes (100) or when using MLP models; representative sampling based methods only perform well in large batch size regimes (10000) or when using ResNet or VGG models."

## Required inputs
- **f(x;θ)**: a network with a softmax output layer, giving `p = f(x;θ) ∈ ℝ^K` and the penultimate activation `z(x;V) ∈ ℝ^d`. Both come from **one forward pass**.
- **the hypothetical label** `ŷ(x) = argmax_i p_i`. No true label is used at selection time.
- **k**: the batch size. The only hyperparameter.

## Optional inputs
- **a restricted ground set**: k-MEANS++ has no quality term whatsoever, so anything you do not want selected has to be removed before seeding.
- **a per-row scalar uncertainty weight** to scale the embedding by, when the full label-space factor is unaffordable (Procedure step 6).
- **an oracle and a retraining loop**, if you run the paper's iterative form rather than a single round.

## Outputs
- **a batch of `k` indices** — no score, no ranking, no threshold, nothing reusable at another budget.
- **the per-row gradient-norm scalar** `c_x`, if you choose to cache it during the forward pass.
- **batch diagnostics**: the log-determinant of the selected batch's Gram matrix and its mean embedding norm, which are what Figure 2 plots.

## Assumptions and prerequisites
- The embedding is frozen at selection time. In a single round the uncertainty term is one static read from an untuned model, which is not the configuration the paper measured.
- The rank-1 structure of the gradient embedding is what makes the factorised distance exact and the storage `m·(K + d)` rather than `m·K·d`. It holds for one softmax output per example and not for a sequence of them.
- Row count is not token count: the sampler optimises geometry and is blind to example length.

## Procedure
1. **Compute `p` and `z` for every candidate**
   Action: One forward pass; the classification head's activations are already computed.
   Why: Both factors of the gradient embedding come out of the same pass, so nothing extra is trained and nothing is backpropagated.
   Note: Cache them. Every later step reads this matrix repeatedly, and re-deriving it dominates the cost.
2. **Form the gradient embedding analytically — there is no backward pass**
   Action: For a softmax head the `i`-th block of `g_x = ∂ℓ_CE(f(x;θ), ŷ)/∂W` is `(g_x)_i = (p_i − I(ŷ=i))·z(x;V)` (Eq. 1), i.e. the outer product `(p − e_ŷ) z(x;V)ᵀ` — **rank 1**.
   Why: Proposition 1 gives its norm in closed form, `‖g_x^y‖² = (Σ_i p_i² + 1 − 2p_y)·‖z(x;V)‖²`; since `ŷ = argmax p`, `ŷ = argmin_y ‖g_x^y‖`, so the hypothetical-label gradient is a **lower bound** on the gradient any true label would have induced.
   Note: The magnitude of this vector is the uncertainty measure and its direction is the diversity coordinate — that is why one k-MEANS++ pass over it delivers both without a mixing weight.
3. **Never materialise the `K x d` embedding**
   Action: Use the released `badge_sampling.py` identity — `dist = ‖p_x−e_ŷ‖²·‖z_x‖² + ‖p_c−e_ŷc‖²·‖z_c‖² − 2·⟨p_x−e_ŷ, p_c−e_ŷc⟩·⟨z_x, z_c⟩` — two mat-vecs per step (one `m x K`, one `m x d`), never an `m x Kd` array.
   Why: Storage becomes `m·(K + d)` instead of `m·K·d`. This identity is the reason BADGE is affordable at all.
   Note: It is also the identity that breaks for sequences (step 6). Without it the entire cost argument collapses.
4. **Seed with k-MEANS++ (Algorithm 2)**
   Action: Draw `c₁` uniformly at random from the ground set; then for `t = 2…k` set `D_t(x) = min_{c∈C_{t−1}} ‖x − c‖₂` and sample `c_t` with probability `D_t(x)² / Σ_x D_t(x)²`. Return the `k` centres as the batch.
   Why: The squared-distance rule is the whole method — no threshold, no weight, nothing to tune.
   Note: Maintain `D` as a running elementwise minimum so each step is one pass over the ground set, not a re-scan of all chosen centres. **Repo quirk**: the released code does not sample `c₁` uniformly — it takes `argmax(‖p−e_ŷ‖²·‖z‖²)`, the single highest-gradient-norm point, contradicting Appendix A.
5. **In the paper, repeat**
   Action: Query the labels, **retrain from scratch** (the authors explicitly avoid warm starting), recompute every embedding, and go again for `T` rounds.
   Why: BADGE's robustness argument rests on the model re-estimating its uncertainty between batches.
   Note: A single-round form is a legitimate reduction, but it removes that mechanism and the paper measured nothing in that configuration. Record which form you ran.
6. **On text, substitute the norm for the label factor — and label it untested**
   Action: For a response of length `L` the analogue of Eq. 1 is `Σ_t (p_t − e_{ŷ_t}) z_tᵀ`. Instead keep only the Proposition 1 scalar, `c_t² = Σ_i p_{t,i}² + 1 − 2·max_i p_{t,i}`, computable on the fly during the forward pass with zero extra storage; cache `c_x = sqrt(mean_t c_t²)` alongside the mean-pooled `z_x` and run k-MEANS++ over `c_x · z_x`.
   Why: Two things break otherwise — the sum is **rank ≤ L**, not rank 1, so the factorised distance in step 3 is no longer exact; and `p_t` is vocabulary-sized.
   Note: This reproduces BADGE's magnitude term exactly and *approximates* its direction term by dropping the `(p − e_ŷ)` direction. **No number in this paper supports the substitution.** Run plain k-MEANS++ over unscaled `z_x` as the control in the same batch.

## Parameters to set
- **k (batch size)** — Role: how many points the sampler returns. How to set: it is the budget; there is nothing else to tune. Default/range: validated at 100, 1,000 and 10,000. Effect: monotone and against you — the larger `k` is, the thinner BADGE's edge over random.
- **the embedding** — Role: defines what "diverse" means. How to set: whichever space you cached. Default/range: the paper's `K x d` gradient embedding at `d` = 256 or 1024. Effect: the sampler does not care what the vectors are, but the paper's claims are about *its* space; substituting hidden states keeps the algorithm and drops the evidence.
- **the first centre** — Role: seeds the whole batch. How to set: pick one convention and record it. Default/range: the paper says uniform, the released code says max-norm. Effect: max-norm makes the batch uncertainty-anchored rather than diversity-anchored; at large `k` the difference is one point in `k`. Record which one you ran.
- **T (rounds)** — Role: the active-learning loop. How to set: the paper runs until `n₀`. Default/range: `T` > 1 in every experiment. Effect: `T` = 1 freezes the uncertainty term and sits outside the tested configuration.
- Not a parameter, and this is the selling point: there is **no uncertainty/diversity mixing weight**. The paper argues that in real active learning hyperparameter sweeps are label-expensive, so working at fixed hyperparameters is a requirement, not a convenience.

## Validation checks
- **Run the plain-embedding control in the same batch**: k-MEANS++ over unscaled `z_x` versus over `c_x·z_x`. Without it an uncertainty-weighted result cannot be separated from a coverage result, and only the unscaled arm has a published analogue.
- **Reproduce Figure 2's diagnostic before training, because it costs seconds.** Compute the log-determinant of the Gram matrix of the selected batch and its mean embedding norm, for the coverage selection, a stratified draw, and uniform random. If the three are indistinguishable, the sampler is inert on your cache and you learned that for free. The paper's own result: uncertainty-only selection sometimes reaches `log det = −∞`, a degenerate batch, while k-MEANS++ never does.
- **Print realized per-source shares against the pool's.** k-MEANS++ flattens toward semantic support, so the most distinctive sources grow unless the ground set was restricted first.
- **Log total training tokens next to a random draw's.** The sampler is length-blind.
- If you weight by `c_x`, report Spearman ρ between `c_x` and response token count on a sample. `c_x` is a mean over positions of a per-token confidence, so it is length-coupled by construction; a large `|ρ|` means the "uncertainty" arm is substantially a length arm.

## Failure modes
- **Believing the batch-size trend runs your way.** BADGE's advantage over random is largest at `B` = 100 and smallest at `B` = 10,000; one large batch in one shot is the paper's weakest cell.
- **Losing the mechanism by running a single round.** With `T` = 1 the uncertainty term is a frozen read from an untuned model.
- **Silently degenerating into plain coverage selection.** Drop the label factor — which the cost arithmetic forces on a language model — and BADGE *is* k-MEANS++ over cached embeddings, with no uncertainty term. That is a legitimate and cheap thing to run, but it must be reported as that, not as "we implemented BADGE".
- **Importing the "diversity works at large batch" reading too confidently.** It rests on one cell: Coreset overtaking random only at `B` = 10,000, by a fraction of a setting, on image and tabular classification.
- **The repo's first-centre choice quietly anchors the batch on uncertainty** by starting from the single largest-gradient point.
- **Rebuilding a `scipy.stats.rv_discrete` over all `m` outcomes at every one of the `k` steps** turns a bandwidth-bound computation into hours. That is an implementation trap, not a method limit; use `np.searchsorted` on a `cumsum`.
- **Margin sampling is the baseline to beat, not Coreset.** Its aggregate is closer to BADGE's than anything else in the study, and it has no diversity mechanism at all.

## Adaptation notes for instruction data selection
- **This is the card to cite for the selection step of an embedding-diversity method.** k-MEANS++ is hyperparameter-free apart from `k`, costs `k` sequential passes over a cached embedding matrix rather than an all-pairs computation, and — by Figure 1 and Appendix G — is statistically indistinguishable from k-DPP sampling in the paper's own head-to-head, while the k-DPP implementation ran out of memory at exactly the larger batch size. **Marked as an adaptation**: that equivalence was measured on gradient embeddings of image and tabular classifiers, not on LM hidden states of chat text.
- **The uncertainty half needs an untested substitution and it must be labelled as one** (Procedure step 6). It preserves BADGE's gradient *norm* exactly and drops its direction; run the unscaled arm as control.
- **Instruction data removes the method's premise.** BADGE hallucinates a label because the label is what it is paying for; an instruction pool already carries every response, so there is no unknown label. The true-label last-layer gradient is computable, but that variant is not BADGE — it is the influence-selection family, whose cheap no-warmup form has already been measured as worth nothing over random.
- **Restrict the ground set before seeding.** k-MEANS++ maximises spread, so on a raw heterogeneous pool it preferentially seeds the most semantically distinct regions — typically safety and multilingual data, which academic benchmarks do not measure. There is no quality term to counterbalance this.
- **Fix multi-turn handling and truncation before the pass, not after.** Embedding caches are keyed by model and truncation length; decide once whether `z_x` pools the first user turn or the whole conversation, because changing it invalidates the cache and costs another full pass.
- **Row budget is not token budget.** With a wide per-source length spread, a coverage-selected batch and a random batch of the same row count can differ several-fold in training tokens, which changes the optimizer schedule as well as the data.

## Implementation notes
- **Selection cost, given a cached `m x d` embedding matrix**: `k` strictly sequential steps, each one mat-vec against the newly chosen centre plus an elementwise `min`, i.e. `2·m·d` FLOPs reading the whole matrix. Total `2·m·d·k` FLOPs and `k` full passes over the matrix. Memory-bound at roughly one FLOP per byte; there is no all-pairs term, and the `k` steps cannot be parallelised away.
- **Storage under the rank-1 identity** is `m·(K + d)` floats; drop the identity and it becomes `m·K·d`.
- **The gradient embedding on a language model is what breaks the budget.** `(p − e_ŷ)` is vocabulary-sized: in fp16 that is 98 KiB per row at `|V|` = 50,257 and 250 KiB per row at `|V|` = 128,256, against `2d` bytes for a hidden state. Once `m·|V|` exceeds device memory, each of the `k` sequential steps streams the whole array over the host bus.
- **The harder problem is structural, not size.** For a sequence the last-layer gradient is `Σ_t (p_t − e_{ŷ_t}) z_tᵀ`, of rank up to `L`, not the rank-1 outer product Eq. 1 assumes. The factorised distance identity does not hold, so reducing a row to one `(p, z)` pair is an approximation with no measurement behind it.
- **The iterative loop costs `T` x (one full-pool forward pass + one retrain from scratch)**, and the authors explicitly forbid warm starting. The single-round form is the affordable one.
- **The Proposition 1 scalar `c_x` costs one float per row** and is computable inside a forward pass that is already scheduled — cheap enough to compute unconditionally and decide later whether to use.
- The released sampler rebuilds a `scipy.stats.rv_discrete` over all `m` outcomes at every step; replace it with `np.searchsorted` on a `cumsum` before running at any real pool size.

## Evidence from the paper
- The paper reports **no absolute accuracies anywhere**. Its aggregate result is a pairwise penalty matrix whose entries count `(dataset, batch size, architecture, budget)` settings where one algorithm beats another by a two-sided t-test at p = 0.05 over 5 runs, weighted so each combination contributes 1. Every learning curve, CDF and runtime plot is a rendered figure whose values are not recoverable.
- Across 33 combinations BADGE beats random about ten times and loses under one — a real but not overwhelming margin. The two are statistically indistinguishable in roughly two thirds of the settings.
- **Pure-diversity selection loses to random in aggregate.** Coreset — furthest-first over penultimate features, the closest published relative of an embedding-coverage objective — is beaten by random more often than it beats random, and its column average is worse than random's.
- Uncertainty-only baselines are routed by BADGE, **except margin sampling**, whose aggregate is second only to BADGE's. Margin has no diversity mechanism at all, so it, not the diversity baseline, is the competitor to beat.
- The batch-size conditioning is the structural finding: BADGE's edge over random is widest at `B` = 100 and narrowest at `B` = 10,000, while Coreset moves the other way and only overtakes random at the largest batch. Verbatim: "uncertainty-based methods perform well only in small batch size regimes (100) or when using MLP models; representative sampling based methods only perform well in large batch size regimes (10000) or when using ResNet or VGG models."
- k-MEANS++ and k-DPP learning curves "nearly perfectly overlap" across seven dataset/architecture pairs, and k-MEANS++ selects batches that are both more diverse and higher-magnitude than a k-DPP's — which the authors attribute to the k-DPP's stochasticity. The k-DPP implementation runs out of memory at `B` = 10,000; k-MEANS++ does not.

## Source paper
- **Title**: Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds
- **Year**: 2019 (v1 09 Jun 2019); v2 24 Feb 2020
- **Venue**: ICLR 2020
- **Paper ID**: arxiv-1906.03671v2
- **URL**: https://arxiv.org/abs/1906.03671
- **Full text read**: https://arxiv.org/html/1906.03671v2. **Figures read directly** (the numbers exist only as printed numerals inside rendered PNGs; the HTML alt text is "Refer to caption"): `comp_matrix_overall.png` (Fig. 4), `comp_matrix_nQuery=_100__.png` and `comp_matrix_nQuery=_10000__.png` (Fig. 20). All other figures are line plots and their values are **not recoverable**.
- **Code read**: https://github.com/JordanAsh/badge — `query_strategies/badge_sampling.py` (`distance`, `init_centers`, `BadgeSampling.query`). The factorised distance there carries a comment crediting the speedup to Appendix D of arXiv:2306.09910.
- **Companion cards**: `diversity-measurement-and-subset-selection-...-arxiv-2402-02318` for the exact-greedy cost arithmetic this replaces; `instag-...-arxiv-2308-07074` for the coverage plateau that bounds what any diversity objective can win.
