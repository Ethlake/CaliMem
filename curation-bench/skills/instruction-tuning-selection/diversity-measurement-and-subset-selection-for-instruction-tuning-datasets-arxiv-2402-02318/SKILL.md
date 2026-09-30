# Diversity Measurement and Subset Selection for Instruction Tuning Datasets

## One-line decision
Use this skill for its *diagnostic* — the log determinant distance (LDD), a scale- and size-invariant scalar that says whether a pool is redundant enough to be worth a diversity selector at all; do not reach for its DPP *selector* when your headline metric is closed-form benchmarks, because there the selector was a wash against random and the paper's own best academic-benchmark result came from a cheap length filter.

## Skill metadata
- **Skill type**: determinantal-point-process subset selection, plus a scalar dataset-diversity diagnostic
- **Paper kind**: operational-method
- **Actionability**: medium — the LDD diagnostic and the normalization trap transfer directly; the selector's headline win does not
- **Evidence quality**: full_paper

## Goal
Two things, and the paper is much stronger on the first:
1. **Measure** how diverse a dataset is with a single scalar, LDD, that is scale-invariant and size-normalized, so you can predict *before* finetuning how much you can prune.
2. **Select** an `M`-row subset by MAP inference under a determinantal point process whose kernel multiplies a similarity term (diversity) by a per-row quality term.

## Problem signature
- Modality: single-turn and multi-turn text instruction/response pairs. Rows longer than **2,048 tokens were dropped** from every dataset before anything else, "to ensure the language model learns to generate the end-of-sequence token properly".
- Data state: a pool that may be internally redundant (one template, one teacher) or already diverse. The method's value is entirely conditional on which — that conditionality is the paper's own framing, not a caveat added here.
- Model requirement: a decoder LM to produce either mean output-token embeddings or LoRA-projected weight gradients. No judge is needed for selection; a GPT-4 judge appears only in evaluation.
- Regime tested: **Llama-7b throughout, full finetune** (3 epochs, lr 2e-5, batch 128, AdamW, no weight decay, 3% linear warmup then linear decay). Nothing smaller and nothing parameter-efficient. Metrics: MMLU, GSM, BBH, TydiQA and Codex-Eval as "Benchmark Avg", plus AlpacaEval win rate against davinci-003 and mean response length; the printed Avg is not the plain mean of the printed columns, so quote it as printed. LDD's predictive claim is measured across **9** instruction-tuning datasets.
- Scale regime: every pool subsampled to **50,000** rows with budget **10,000**, i.e. a fixed **20%** ratio in every table. Figure 6 sweeps the budget on four datasets but only as plotted curves; no ratio below 20% is tabulated anywhere.
- **Pool size is deliberately held constant.** Datasets are capped at 50,000 "to control for the effect of dataset size", and Figure 1's caption explains that raw `log det(L)` is dominated by dataset size — which is exactly why LDD exists. On scale the paper makes one *claim*, not a measurement: greedy MAP "is a feasible solution for selecting instruction tuning datasets at the current scale of several hundred thousand examples."

## Use when
- You need a cheap scalar that says "is this pool redundant?" before committing a training run to a selector. That is what LDD is for and it is the paper's strongest result.
- Your pool is known-redundant. On the low-diversity pool the diversity selector helped; on the high-diversity one the paper states plainly that "random selection is a strong baseline".
- You want a principled way to *combine* an existing per-row quality score with a diversity term rather than picking one. Equation 1 gives that with a single knob.

## Do not use when
- Your target metric is closed-form benchmarks. The DPP variants barely moved Benchmark Avg while costing several MMLU points on the redundant pool; the paper's large numbers are all judge win rate, which it *itself* documents as length-biased.
- Your pool is already diverse. The Discussion says so directly: the benefit "diminishes when applied to more diverse datasets. In such cases, selecting datasets randomly after basic text deduplication may be adequate."
- You cannot afford a per-example backward pass. The embedding-only version is affordable but is the version that did *not* produce the paper's effect on the redundant pool, and it is also the version whose LDD does not predict.

## Required inputs
- **pool**: rows of text; an id and a source field are sufficient alongside the messages.
- **representation** `x_i`, one of: `Llama ∇θℓ` (the paper's choice) — the LoRA-projected weight gradient of the response's mean log-likelihood, **L2-normalized to unit length**, D = 4096; `Llama Emb` — mean output-token embedding, D = 4096; or `MpNet Emb` — mean output-token embedding of the *instruction only* from an encoder model, D = 768.
- **budget** `M`: how many rows to keep.

## Optional inputs
- **quality score** `q_i`: any per-row scalar, folded in through Equation 1. The paper's best was output token count — computable with no model at all.
- **reference set** `R`: `N` vectors sampled uniformly on the surface of the unit `D`-sphere. Needed only for LDD, never for selection.
- **a bucketing** (clusters or source labels) if the exact greedy is unaffordable at your pool size.

## Outputs
- **a selected subset** of `M` rows, produced by a deterministic greedy — not a sample.
- **LDD**, one scalar per dataset, comparable across datasets of different size and scale. Smaller means more diverse.
- **the greedy marginal-gain curve** `Δ_n`, which is the diagnostic's raw material and is informative long before the greedy finishes.

## Assumptions and prerequisites
- Representations must be **L2-normalized**. This is a correctness condition, not a tuning choice: the unnormalized run collapsed the selection to very short responses.
- The kernel must be full-rank. With feature dimension `D ≪ M`, an inner-product kernel gives `det(L_Y) = 0` for every `|Y| > rank(L)`, so the most likely subset is capped at `rank(L)` and the greedy terminates early.
- LDD's predictive property was established in gradient space only; the same formula over embeddings gives the metric without the property. And a diversity objective maximises coverage of the *representation* space, so whatever region of the pool is most distinctive gets protected regardless of whether anything scores it.

## Procedure
1. **Build the representation**
   Action: For embeddings, one forward pass, mean-pool the output token states, L2-normalize. For the gradient representation, attach LoRA adapters at initialization with `A ~ N(0, 1/r)` and `B = 0`, so the forward pass is unchanged and `A` acts as a distance-preserving Johnson–Lindenstrauss projection; then `∇_B ℓ = ∇_W ℓ · Aᵀ` falls out of one backward pass per row at cost `r` per row of `W` instead of `n`. Concatenate `vec(∇_B ℓ)` over all fully-connected layers, apply a **second, sparse JL transform** to reach a storable `D`, and L2-normalize.
   Why: The gradient space is the only one in which LDD predicts downstream performance, and it is the representation behind the paper's selection result.
   Note: The authors tried summing the rows of `∇_B ℓ` down to a length-`r` vector instead of keeping `m` vectors of length `r`; that "induce[s] a larger pairwise distance error". Do not do it.
2. **Form the kernel**
   Action: `K_ij = exp(-γ‖x_i - x_j‖²)`; for unit-norm `x` this equals `exp(2γ x_iᵀ x_j)`.
   Why: An RBF kernel is full-rank, so subsets larger than the feature dimension retain nonzero probability.
   Note: Never use an inner-product kernel here — it silently caps the achievable subset size at `rank(L)`.
3. **Fold in quality**
   Action: `L = diag(e^{βq}) K diag(e^{βq})` with `β = λ / (2(1-λ))`, which makes `log P(Y) ∝ λ Σ_{i∈Y} log q_i + (1-λ) log det(K_Y)`.
   Why: One knob spans the whole family — `λ`=0 is pure diversity, `λ`=1 is pure quality ranking.
   Note: In the paper's own tables this knob bought about a tenth of a point over the pure quality ranking. Set it, but do not expect it to carry the result.
4. **Run greedy MAP**
   Action: Chen et al. (2018) fast greedy — at each step add `argmax_i [log det(L_{S∪{i}}) - log det(L_S)]`, maintained by an incremental Cholesky. Stated complexity **O(NMD) time, O(N(M+D)) memory**; the kernel entries at each iteration parallelize on GPU at `O(ND)` extra memory. Stop at `M` rows.
   Why: Exact MAP is intractable; this greedy is the standard tractable substitute.
   Note: The `M` steps are strictly sequential, so the wall-clock does not parallelize away. See `## Implementation notes` for what to do when `N·M²` stops being affordable.
5. **Compute LDD as the diagnostic**
   Action: Run the same greedy to completion on the pool and on the hypersphere reference set, then `LDD = (1/N) log( det(R) / det(L) )`, equivalently `(1/N) Σ_n (Δ_n(R) - Δ_n(L))` over the greedy marginal gains. Smaller means more diverse.
   Why: Both the scale-invariance and the size-invariance come from these two operations. Plain `log det(L)` has neither and is useless for comparing datasets.
   Note: You do not have to run to `N`. Capping the greedy at `n ≪ N` on both the pool and the reference set and comparing the marginal-gain *curves* gives the same diagnostic far more cheaply.
6. **Finetune and evaluate**
   Action: Train on the selected subset and score it against a random subset of the same size.
   Why: The selector has no internal self-check; only the downstream run distinguishes a working kernel from an inert one.
   Note: Report response length alongside every metric — in this paper it is the variable that explains the judge scores.

## Parameters to set
- **γ (RBF bandwidth)** — Role: locality of the repulsive force. How to set: the paper says "the choice of γ is not critical, as long as the greedy MAP inference algorithm does not terminate prematurely and that the kernel values do not underflow" — those two failure modes are the actual constraint, so check for both. Default/range: **1** for normalized gradients and for `MpNet Emb`, **10** for `Llama Emb`, **0.01** for unnormalized gradients. Effect: too small and the kernel saturates; too large and it underflows and the greedy stops early.
- **λ (quality/diversity mix)** — Role: Equation 1's knob. How to set: the only value reported with numbers is heavily quality-weighted. Default/range: **0.9**, combining output token count with normalized-gradient diversity; Figure 5 sweeps it but reports only a plotted length-adjusted win rate. Effect: small — about a tenth of a point either way in both tabulated cases.
- **normalization** — Role: not a tuning knob, a correctness condition. How to set: always L2-normalize. Default/range: unit norm. Effect: the unnormalized run collapsed to 34-token responses and the worst win rate in the paper.
- **D (feature dimension)** — Role: size of the representation and of the hypersphere reference set. How to set: match the representation. Default/range: 4096 (decoder LM) / 768 (encoder). Effect: must exceed nothing in particular for an RBF kernel, but with an inner-product kernel it hard-caps the subset size.
- **budget M** — Role: rows kept. How to set: inside the validated ratio if you can. Default/range: **20% of the pool** in every table. Effect: untested below that ratio; no number exists to quote for a much tighter budget.

## Validation checks
- **Check the greedy did not terminate early.** If `det(L_S)` underflows or the marginal gain reaches zero before `M` rows, γ is wrong or the kernel is rank-deficient. This is the paper's own stated γ criterion.
- **Report the token count of the selected subset, not just the row count.** Every method in the paper that raised the judge win rate also raised mean response length. Length is the confound; measure it explicitly.
- **Always compare against random at the same budget, and against a plain length filter.** On the redundant pool, selecting on *input* length beat every DPP variant on Benchmark Avg and also beat training on the full pool.
- **Compute LDD before committing.** If the pool's LDD is close to the reference set's — i.e. it is already diverse — the paper's Discussion says random-after-dedup is adequate and a diversity selector will not pay.
- **Watch MMLU specifically.** It was the column that moved most, and most negatively, under gradient-space DPP.

## Failure modes
- **Unnormalized representations collapse to short rows.** The unnormalized gradient run produced a mean response length of **34 tokens** and the lowest win rate in the paper. The Introduction gives the mechanism: gradient-diversity active learning "prioritized data points with short responses or those with large weight gradient norms." L2-normalize, always.
- **The reported win is length, not diversity.** Win rate is monotone in mean response length across the whole table, and the paper says out loud that the "GPT-4 judge favors more verbose responses". A benchmark suite with no length reward has nothing for this gain to attach to.
- **The selector is inert on diverse pools.** All three DPP variants landed on the same benchmark average there, the embedding variant scored *below* random on win rate, and the λ knob added nothing on top.
- **Rank deficiency silently caps the subset.** Inner-product kernels give every subset larger than `rank(L)` probability zero.
- **LDD is only predictive in gradient space.** Figure 4: neither embedding-based LDD correlates with downstream performance. Computing LDD from cheap embeddings gives you the metric without the property that made it useful.

## Adaptation notes for instruction data selection
- **The obvious cheap version of this method is a baseline, not a result.** Bucketing the DPP by an existing categorical field and allocating a per-bucket budget *is* the cheap approximation of a block-diagonal DPP — and it is also, structurally, what a published per-source mixture recipe already does. A proposal of the form "stratify by source, then select within source" has proposed the incumbent. The DPP contributes something only where it does what stratification cannot: **within-bucket repulsion in a continuous space, and cross-bucket repulsion between near-duplicate rows sitting in different buckets.** Both must be tested against a stratified control, not against uniform random.
- **Clusters, not source labels, is the version with headroom.** The paper's diversity axis is continuous and far finer than a handful of provenance labels. If bucketing is needed for cost — and it will be — use k-means with `K` in the thousands over cached embeddings, so the block-diagonal approximation is still doing something.
- **A wide length spread breaks the row budget.** Any DPP that ends up selecting longer rows silently increases training tokens, which changes the effective LR schedule and the wall-clock, not just the data. Constrain total tokens or at least report them.
- **The paper's most actionable finding for benchmark metrics is not the DPP.** Selecting on *input* length produced the best Benchmark Avg on the redundant pool — above random and above training on the full pool — while leaving mean response length flat, so it is not the win-rate length hack. It is computable from the messages alone, it is a different axis from this card's, and on the already-diverse pool its effect was much smaller. Treat it as a cheap candidate, not a promise.
- **A diversity objective actively protects the off-target slice.** Safety and multilingual data occupy distinctive regions of the representation space, so a DPP will spend budget there — the opposite of what a benchmark-facing selection wants. Either restrict the ground set before selecting, or expect the subset to cover data nothing scores.
- **Two preprocessing decisions must be made deliberately rather than inherited.** The paper's 2,048-token cut is source-correlated and removes a nontrivial, uneven slice of a heterogeneous pool, hitting long-form sources far harder than short ones. And its `ℓ` is the mean log-likelihood of *the response conditioned on the instruction* — for multi-turn rows, fix which turns count or the representation is not comparable across sources.

## Implementation notes
- **Representation cost, cheap path**: one forward pass per row, cacheable, reusable by every later selection and by every other embedding method. Storage is `N·D` floats.
- **Representation cost, the paper's own path**: one backward pass per row at batch size 1, which resists batching — budget roughly 3x a forward pass *and* the loss of batch parallelism. The paper's headline needs this path.
- **Selection is where it blows up, and it is quadratic in the budget.** Chen et al.'s fast greedy keeps, for each of `N` remaining items, a Cholesky row as long as the number already selected: memory `O(N·M)` floats on top of the `N·D` features, and compute `Σ_k O(N·k) + O(N·D)` = `N·M²/2` MACs of memory-bound work plus `M·N·D`. The rank-1 term alone streams `Σ_k N·k·2` bytes through memory in fp16, and the `M` steps are strictly sequential.
- **Shrink `N` first (linear, exact).** Cost is linear in `N`, so a cheap prefilter or a random downsample of the candidate pool buys a proportional speedup and moves you toward the pool size the paper actually ran. You pay by throwing away candidates before the selector sees them.
- **Bucket, then select within buckets (quadratic win).** MiniBatchKMeans over the embedding matrix is minutes on CPU; allocating budget per bucket turns `N·M²` into `Σ_b N_b·M_b² ≈ N·M²/B²` for `B` buckets. You pay by replacing the kernel with a block-diagonal one — all cross-bucket repulsion is discarded, so it is no longer a DPP over the pool but `B` independent DPPs.
- **Stochastic greedy** (Mirzasoleiman et al., 2015 — *not* in this paper): evaluate a random `(N/M)·ln(1/ε)` candidates per step instead of all `N`, with a `(1 - 1/e - ε)` guarantee instead of `(1 - 1/e)`. Best cost/fidelity trade here, and it composes with bucketing. **Lazy greedy** (Minoux) is the weaker option — it reduces the *number* of gain evaluations, never the cost of one, and helps least when gains decay slowly, which is exactly the regime an RBF log-det kernel is in.
- **LDD is far cheaper than selection if you cap it.** Run the greedy to `n ≪ N` on the pool and on the reference set and compare marginal-gain curves; the curve shape is the diagnostic.

## Evidence from the paper
- Every result is a Llama-7b full finetune on a 50,000-row pool keeping 10,000 rows, scored on five academic benchmarks plus a GPT-4 preference win rate and mean response length.
- **The diagnostic is the strongest claim.** Across nine instruction-tuning datasets, LDD computed in the normalized weight-gradient space correlates with post-finetune instruction-following performance at Pearson **−0.85** and Spearman **−0.85**. Figure 4 shows this holds *only* for the gradient representation; neither embedding-based LDD predicts.
- **On academic benchmarks the selector is a wash.** The DPP variants moved Benchmark Avg by a fraction of a point over random on both pools, and on the redundant pool the gradient-space DPP cost several MMLU points against random and many more against training on all the data.
- **Every large number in the paper is judge win rate, and win rate tracks response length monotonically across the entire table.** The authors state the mechanism themselves: "GPT-4 judge favors more verbose responses."
- **The method's value is conditional on redundancy, by the paper's own account.** On the already-diverse pool all three DPP variants landed on the same benchmark average, the embedding variant fell below random on win rate, and the Discussion concludes that random selection after basic deduplication "may be adequate".
- **Normalization is load-bearing.** The unnormalized gradient representation collapsed the selection to a mean response length of 34 tokens and the worst win rate in the paper — a concrete instance of gradient-diversity selection preferring short responses.
- **The best academic-benchmark result in the paper is not the DPP.** A plain input-length filter beat every DPP variant on Benchmark Avg on the redundant pool and also beat training on the full pool, while leaving response length flat; on the diverse pool its margin shrank to almost nothing.

## Source paper
- **Title**: Diversity Measurement and Subset Selection for Instruction Tuning Datasets
- **Authors**: Peiqi Wang, Yikang Shen, Zhen Guo, Matthew Stallone, Yoon Kim, Polina Golland, Rameswar Panda (MIT / MIT-IBM Watson AI Lab)
- **Year**: 2024 (v1, 2024-02-04)
- **Venue**: not stated on the arXiv abs page; the keywords field reads "Machine Learning, ICML". **Paper ID**: arxiv-2402.02318v1
- **URL**: https://arxiv.org/abs/2402.02318
- **Full text read**: https://arxiv.org/html/2402.02318v1
