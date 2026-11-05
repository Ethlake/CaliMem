# TAGCOS: Task-agnostic Gradient Clustered Coreset Selection for Instruction Tuning Data

## One-line decision
Take the *structure* — cluster the pool, then fill a per-cluster quota with a greedy gradient-matching selector — and weigh it separately from the *features*: the gradient featurization carries the same per-example backward-pass bill as LESS, and a task-agnostic objective is a structural mismatch whenever you already know the benchmark suite you will be scored on.

## Skill metadata
- **Skill type**: representation — gradient-space clustering plus per-cluster coreset selection, with no validation set
- **Paper kind**: operational-method
- **Actionability**: low as published — the gradient features dominate the cost and the task-agnostic objective discards information that a fixed benchmark suite hands you for free; the cluster-then-quota structure is separable and cheap on its own
- **Evidence quality**: full_paper

## Goal
Pick a coreset whose *gradients* reconstruct the full pool's gradients, without reference to any downstream task: represent each row by a projected Adam gradient, K-means the pool, then in each cluster greedily choose a weighted subset whose gradient sum best matches that cluster's mean gradient.

## Problem signature
- Modality: text instruction-response pairs.
- Data state: a large heterogeneous mixture of many named source datasets, no labels, **no validation set** — that is the point of "task-agnostic".
- Scale regime: 17 datasets, 1,068,549 rows → 5% = 53,427 rows. The paper tests 5%, 25% and 100%, and nothing below 5%.
- Model requirement: a model you can run per-example backward passes on, after a warmup LoRA run.
- Paper's regime: Llama-2-7B throughout, plus one transfer check onto Mistral-7B. **Nothing below 7B appears anywhere, not even in an appendix.** Evaluated on TydiQA, MMLU and BBH only. Its mixture is chat-heavy — Baize (210,311) plus ShareGPT (168,864) is a third of it. Pool growth is not studied and the Limitations section names it as the bottleneck: "The gradient feature computation stage limits its scalability to larger datasets."

## Use when
- You do not know what you will be evaluated on and want a general-purpose shrink of a mixture. That is the condition the method is designed for.
- You want the mixture's composition preserved rather than re-weighted.
- You can pay for per-example gradients over the whole pool.

## Do not use when
- The objective is a fixed benchmark suite. A targeted method dominates by construction; TAGCOS deliberately throws that information away.
- You need the selection to *change* the mixture. Its budget rule `r_k = |C_k|/|D| × M` allocates in proportion to cluster size, so the coreset reproduces the pool's histogram — including whatever share of the pool no benchmark measures.
- You cannot afford one backward pass per row per checkpoint over the whole pool.

## Required inputs
- **pool** `D`: instruction rows, unlabelled.
- **base model** with LoRA.
- **warmup checkpoints**: from LoRA training on a random 5% of `D` for 4 epochs, learning rate 2e-5, batch size 32. The paper's checkpoint ablation says to use checkpoints "sampled before convergence".
- No validation set, no labels, no scorer. That part is genuinely light.

## Optional inputs
- **existing group labels** (a `source` field or similar) — free, exact, and worth cross-checking the learned clusters against.
- **a non-proportional allocation rule**, if you want the coreset to reshape the mixture instead of preserving it. The paper never tests one.
- **cached forward-pass embeddings**, if you intend to substitute them for gradient features — see Implementation notes for what that costs you.

## Outputs
- **a coreset** of the requested size, with per-row weights `w` from the OMP fit.
- **a cluster assignment per row** plus the per-cluster budgets, reusable independently of the selector.
- **a per-cluster OMP residual curve**, the diagnostic for whether a cluster contributed anything at all.

## Assumptions and prerequisites
- Warmup training has already happened. Untrained gradients carry no signal, exactly as in LESS.
- Matching a cluster's summed gradient is a good first-order proxy for producing the same training update — that is the entire argument for the objective.
- The pool's existing proportions are worth preserving; the budget rule is proportional by construction, so this is an assumption, not a result.
- Two featurization decisions the paper does not make for you: how gradients from multiple warmup checkpoints combine into one feature vector, and whether that vector is L2-normalized before K-means.

## Procedure
1. **Warmup LoRA training**
   Action: LoRA-train the base model on a random 5% of `D` for 4 epochs, LR 2e-5, batch size 32.
   Why: Untrained gradients carry no signal; the features are only meaningful after the model has begun to fit the distribution.
   Note: The checkpoint ablation says to sample checkpoints from *before* convergence, but never defines which steps qualify.
2. **Compute gradient features for every row**
   Action: Take the per-example LoRA gradient at batch size 1, convert it to the Adam direction `m^(t+1)/(sqrt(v^(t+1)) + ε)`, then project with a Rademacher matrix `Π ∈ R^(P × d)` to **d = 8192**.
   Why: The LoRA gradient is small relative to the full parameter set — "less than 2% the size of θ" for Llama-2-7B — and the projection makes it storable.
   Note: The paper does not state how the multiple checkpoints' gradients are combined into the single feature `g_i` that gets clustered (concatenated? averaged?), nor whether `g_i` is normalized. K-means on unnormalized gradients is dominated by gradient magnitude, which is a length/loss proxy, not a content signal. Decide and record both.
3. **Cluster**
   Action: K-means with **K = 100** over the 8192-dim features.
   Why: Instruction mixtures are multi-modal; one global greedy selection would collapse onto the largest mode.
   Note: Report the cluster-size histogram — one giant cluster plus many slivers means the features are not separating anything.
4. **Allocate the budget proportionally**
   Action: `r_k ← |C_k|/|D| × M`, where `M` is the total budget.
   Why: It preserves the mixture, which is the task-agnostic position: with no evaluation in view, the pool's own proportions are the best available prior.
   Note: This makes the coreset's source histogram a near-copy of the pool's. If that is not what you want, this line — not the selector — is the one to change.
5. **Select inside each cluster by OMP**
   Action: Orthogonal Matching Pursuit on the regularized reconstruction error `Err_λ(w, D_sub^k, D^k) = Err(w, ...) + λ‖w‖²` subject to `|D_sub^k| ≤ d_k`; greedily add the row whose gradient best reduces the residual against the cluster's mean gradient. **Tolerance 0.01.**
   Why: A coreset whose weighted gradient sum reproduces the cluster's gradient is, to first order, a coreset that produces the same training update.
   Note: Residuals should fall monotonically toward the tolerance. A cluster that terminates immediately contributed nothing.
6. **Train**
   Action: LoRA, LR 2e-5, 4 epochs, context length 1,024, batch size 32.
   Why: Matches the warmup recipe, so the gradients the coreset was built from describe the run it is used for.
   Note: The selection transfers to a different base model without recomputing gradients — the paper demonstrates it once, onto Mistral-7B.

## Parameters to set
- **K (clusters)** — Role: how finely the pool is partitioned before selection. How to set: tune it; do not inherit it. Default/range: 100, from a sweep over {10, 20, 50, 100, 200}. Effect: the sweep spans **1.87 points**, which is *wider* than the method's entire margin over uniform random (1.56), and is non-monotone with no seed count or variance reported. K=100 is tuned on that benchmark set, not a transferable constant.
- **checkpoint sampling** — Role: which warmup checkpoints supply gradients. How to set: use pre-convergence checkpoints. Default/range: no rule is given for which steps count as pre-convergence. Effect: 1.74 points between "before convergence" and "all training steps" — a large swing from an underspecified choice.
- **d (projection dim)** — Role: size of the projected gradient feature. Default/range: 8192, as in LESS. Effect: sets the feature store size linearly and nothing else that is measured.
- **OMP tolerance** — Role: stopping criterion for the greedy loop. Default/range: 0.01. Effect: interacts with `r_k` — a loose tolerance ends selection before the quota is filled.
- **selection ratio** — Role: total budget as a fraction of the pool. Default/range: 5% is the headline and the smallest ratio tested; 25% was also run. Effect: 5% → 25% bought +0.12 average for five times the data, so the curve is flat above the headline and entirely unmeasured below it.

## Validation checks
- Feature sanity before clustering: check whether `‖g_i‖` correlates with example token length. If it does and the features are unnormalized, K-means is clustering by length and the pipeline is a length filter in disguise.
- Cluster quality: report the size histogram and the largest cluster's share. One giant cluster plus many slivers is a failed featurization, not a partition.
- Cross-check clusters against whatever free group labels the pool already ships, as a cluster-versus-source contingency table. If the clusters are near-isomorphic to the labels, the expensive featurization recovered something you already had.
- Proportional allocation is a no-op check: a coreset built with `r_k = |C_k|/|D| × M` should have almost the same source histogram as the pool. If it does not, the allocation code is wrong; if it does, confirm that is what you wanted.
- OMP residual per cluster should fall monotonically and reach the 0.01 tolerance.

## Failure modes
- **Unnormalized gradient features.** Not specified in the paper. K-means then keys on magnitude, and any pool with a wide response-length spread turns the clustering into a length partition.
- **Copying K=100 without checking.** The K ablation moves 1.87 points, more than the method's whole margin, on one particular mixture.
- **Expecting the win to survive a feature swap.** Every ingredient measured alone sat at or below random. The result is a property of the combination, not of gradients, clustering, or OMP individually.
- **Using a task-agnostic objective against a task-specific score.** When the evaluation is a fixed named benchmark suite, a method whose stated advantage is *not* using that information is giving away the one lever the pool actually offers.
- **Trusting single-run numbers.** No seeds, no variance, and headline gaps around 1.5 points.

## Adaptation notes for instruction data selection
- **The clustering step is often already half-done.** Instruction pools usually ship a `source` field — a free, exact, human-meaningful partition. The honest question TAGCOS raises is therefore not whether to cluster but what the per-cluster quota should be, and TAGCOS answers "proportional", which on an existing mixture is uniform random. The interesting version of this method is the one it did not test.
- **Preserving composition preserves *that* composition.** The paper's mixture is chat-heavy; a math- or code-heavy pool inherits its own proportions, which are not the ones the result was measured under. Proportional allocation also hands budget to whatever share of the pool no benchmark measures, since nothing in the method knows about the evaluation.
- **A close average can hide a single-benchmark regression.** The coreset came out above full-data training on one benchmark, level on another, and nearly five points down on MMLU. With only a handful of benchmarks, check each one.
- **Rows, not tokens.** Proportional row selection with no length control implicitly fixes a token budget you did not choose, and instruction pools have wide per-source length spreads. Log selected tokens alongside rows.
- **Nothing here was measured below 7B.** A sibling gradient method at least ran small models as selectors; TAGCOS stops at 7B on both ends. Any expectation of transfer to a small target is extrapolation, not evidence.

## Implementation notes
- **The paper reports no hardware, no GPU-hours and no runtime anywhere.** It names gradient feature estimation as its bottleneck and leaves everything else unquantified.
- **Compute scales as one warmup LoRA run over 5% of the pool, then one per-example forward+backward at batch size 1 for every row, per checkpoint** — `N` full passes for `N` checkpoints — plus the projection. It is the same construction as LESS, so it inherits the same bill; measure it by timing a thousand rows rather than trusting any extrapolation.
- **Storage scales as `|D| × d × 2` bytes in fp16 per checkpoint** — at d=8192 that is 16 KB per row per checkpoint, so four retained checkpoints cost 64 KB per row. The same formula reproduces LESS's reported figure exactly at their pool size, so it is calibrated.
- **The paper's own contribution is cheap; only what it inherits is expensive.** K-means at K=100 over 8192-dim features is minutes to an hour with MiniBatchKMeans or a GPU k-means, and per-cluster OMP costs roughly `r_k × |C_k| × d` multiply-adds per cluster — seconds on a GPU. Clustering plus OMP is not the problem; the gradients are the entire bill.
- **The cheap substitute is to run the clustering and quota steps on cached forward-pass embeddings** (one forward pass, no backward pass, reusable across runs) instead of gradients. Three cautions come from the paper's own results, not from outside it: (a) its representation-feature baselines, K-Center over BERT and over Llama embeddings, both *lost* to uniform random — this is exactly the swap the table measures as negative; (b) OMP alone on gradients was worth +0.03 and clustering alone on gradients was worth −3.8, so the +1.56 lives entirely in an interaction only ever tested with gradient features; (c) proportional allocation reproduces the pool histogram whatever the features are. If the clustering structure is used at all, the lever worth pulling is **non-proportional** allocation across clusters — a change to the method, with no published result behind it.

## Evidence from the paper
- At 5% of a 1,068,549-row 17-dataset mixture on Llama-2-7B, TAGCOS averaged **48.35** across TydiQA/MMLU/BBH against uniform random's **46.79** — a **+1.56** margin, and the paper's headline claim.
- The ingredient decomposition is the more useful finding: **five of the seven baselines lose to uniform random.** Gradient features with a different selector (K-Center over gradients) landed 3.8 points *below* random, and OMP on gradients without clustering matched random to within +0.03. The gain exists only in the combination.
- Against training on the full pool, 5% recovers most of the average (48.35 vs 49.58) but the shortfall is concentrated, not spread: the coreset is above full-data on TydiQA, level on BBH, and **4.95 points down on MMLU**. Going from 5% to 25% bought +0.12 for five times the data.
- The selection transfers across base models: a subset chosen with Llama-2-7B gradients and trained on Mistral-7B, without recomputing gradients, beat uniform there by +1.91.
- Evidence quality is thin. Single numbers throughout, no standard deviations and no seed count, while the K ablation alone swings 1.87 points and the checkpoint-sampling choice 1.74 — both wider than the headline margin they are meant to support.
- **No comparison to LESS is run anywhere in the paper.** LESS is cited once in related work, as using gradients and influence functions to match a validation set. The two share the Llama-2-7B / MMLU / TydiQA / BBH setup but not the pool or the training recipe, so their numbers are not comparable across papers.

## Source paper
- **Title**: TAGCOS: Task-agnostic Gradient Clustered Coreset Selection for Instruction Tuning Data
- **Year**: 2024 (v1, 21 Jul 2024)
- **Venue**: none stated on the arXiv page
- **Paper ID**: arxiv-2407.15235
- **URL**: https://arxiv.org/abs/2407.15235
- **arXiv ID**: 2407.15235 (full text read at https://arxiv.org/html/2407.15235v1)
