# SMART: Submodular Data Mixture Strategy for Instruction Tuning

## One-line decision
Use SMART when a labelled pool has many mutually redundant groups and you need both a principled split of the budget across them and a non-random pick inside each; do not carry over its "prune to 16 representative tasks" headline, which was measured on 1,840 near-duplicate FLAN tasks and needs that redundancy to exist.

## Skill metadata
- **Skill type**: two-stage submodular selection — budget allocation across groups, then instance selection within each group
- **Paper kind**: operational-method
- **Actionability**: high for the two-stage structure and the allocation rule; low for the task-pruning claim, which requires a large redundant task set
- **Evidence quality**: full_paper

## Goal
Given `M` task datasets and a total budget of `N'` (prompt, response) pairs, decide **which** `M' ≤ M` tasks to keep, **how many** rows to take from each, and **which** rows — as two cardinality-constrained submodular maximizations run back to back.

## Problem signature
- Modality: (prompt, response) pairs with a reliable **task/group label already attached**. The method is undefined without a partition.
- Data state: many tasks, expected to be mutually redundant. FLAN 2022's 1,840 tasks contain dozens of near-duplicate NLI/QA tasks; that redundancy is what Stage 1 exploits.
- Scale regime: ground set **17,591,640** rows across 1,840 tasks; budgets **25K / 50K / 100K / 200K / 400K** = **0.14% – 2.27%**. The ground set is fixed throughout — only `N'` and `M'` vary, so nothing is reported about how the method behaves as the pool grows.
- Model requirement: a sentence encoder only (GTE-large, 340M). Selection is **model-free** — one mixture is computed and reused across every LLM. No judge, no gradients, no warmup training.
- Paper's regime: three 7B base models (Llama-2-7B, Mistral-7B, Falcon-7B), full finetunes at 1 epoch, batch 64; evaluated by exact match on MMLU (57 tasks) and BBH (23 tasks), zero-shot. No instruction-following, math, or open-ended metric anywhere.

## Use when
- You have a partition and must split a fixed budget across its parts, and "proportional to part size" and "equal per part" are both unsatisfying. That is exactly the problem SMART solves.
- You want the within-group selection to be non-random. Stage 2 is the part of SMART with the least competition from a proportional-random incumbent.
- Your groups are numerous and redundant. The mechanism is "sample more from a few representative NLI tasks and less from the others."

## Do not use when
- Your partition is small and already curated. Stage 1 is then a greedy over a tiny similarity matrix, and the redundancy it exists to find is not there.
- Your benchmark set includes algorithmic/symbolic reasoning at a tight budget. SMART **lost to plain proportional mixing on BBH** at the two smallest budgets, and by 6.4 points on BBH-Algorithmic at 50K.
- You need the result to hold across base models. It replicated on Llama-2-7B and essentially vanished on Mistral-7B.

## Required inputs
- **task datasets** `D = {T_1, …, T_M}` with row counts `N_{T_i}`.
- **sentence encoder**: GTE-large (340M, BERT-based) in the paper; any encoder producing one vector per prompt serves, since the mixture is model-independent.
- **prompt embeddings** for every row; **task embeddings** = the **mean of that task's prompt embeddings** (following Vu et al. 2020). Similarity is **cosine** at both levels.
- **task budget** `M'` and **instance budget** `N'`.
- **f₁, f₂**: two submodular functions, treated as hyperparameters.

## Optional inputs
- **template variants** per task, where rows carry them — the paper splits each task's allocation equally across its zero-shot and few-shot templates.
- **λ** for Graph Cut, needed only when Graph Cut is one of the two chosen functions.
- **a cheap held-out proxy metric**, so `f₂` can be picked without a finetune per candidate.

## Outputs
- **a selected subset** of `N'` rows, the union of the per-group picks.
- **a per-group allocation** `N'_j`, derived from the greedy's marginal gains rather than from group sizes.
- **the marginal-gain curve** over groups, which is the diagnostic for whether the allocation has degenerated.

## Assumptions and prerequisites
- Every row carries a trustworthy group label; without a partition there is no Stage 1.
- Redundancy between groups exists and is visible in mean-prompt-embedding cosine space.
- Only the prompt is embedded, so response content, length, and quality never enter selection.

## Procedure
1. **Embed every prompt once, then build the task kernel**
   Action: Encode the *prompt* only and cache the vectors; set `task_emb[T_i] = mean_j prompt_emb[i][j]` and `K_task = cos_sim(task_embs)`, an M×M matrix.
   Why: The mixture is model-independent, so the pass is reused by both stages and every later run; the mean prompt embedding is the paper's group representation.
   Note: Multi-turn rows have no single prompt — fix one rule (first user turn, or the concatenation), apply it uniformly, or task embeddings stop being comparable across groups.
2. **Stage 1 — weighted task subset selection**
   Action: Greedily maximize `f₁` over `D` with cardinality `M'`, keeping **both** the selected tasks and the **marginal value gains** `g_j` the greedy emits at each step.
   Why: The gains, not the membership, are the point — they are the task importance scores.
   Note: Plot the gain curve as you go. A cliff after the first few picks means `f₁` is degenerate for this pool.
3. **Turn gains into budgets**
   Action: Second-order Taylor-softmax over the gains: `N'_j = (1 + g_j + 0.5·g_j²) / Σ_k (1 + g_k + 0.5·g_k²) × N'`.
   Why: The `1 +` floor means no selected task gets zero and the max/min allocation ratio stays bounded, unlike a plain softmax.
   Note: This is a *softer* reallocation than it looks; against an already hand-weighted mixture it will move things only mildly.
4. **Stage 2 — instance selection**
   Action: Within each selected task independently, build `K = cos_sim(prompt_embs of that task)` and greedily maximize `f₂` with cardinality `N'_j`. Union the results.
   Why: Replaces the random within-group sampling that a proportional-mixing baseline leaves untouched.
   Note: This step is quadratic in group size and is where essentially all the cost sits — see Implementation notes.
5. **Split each per-task budget across templates**
   Action: Distribute `N'_j` evenly over that task's zero-shot and few-shot templates.
   Why: Longpre et al. found an equal zero-/few-shot split best on held-out tasks.
   Note: Skip entirely for pools whose rows have no template variants — this step is a FLAN artifact.

The three submodular functions (Table 1), all monotone submodular, so naive greedy gives `f(S_greedy) ≥ (1 − 1/e)·f(S*)` — the best any polynomial-time algorithm achieves unless P=NP:

- **Facility Location**, `f(X) = Σ_{i∈V} max_{j∈X} s_ij` — models **representation**.
- **Graph Cut**, `f(X) = Σ_{i∈V, j∈X} s_ij − λ Σ_{i,j∈X} s_ij` — trades representation against diversity via λ.
- **Log Determinant**, `f(X) = log det(S_X)` — models **diversity**.

## Parameters to set
- **f₁ (task selection)** — Role: scores groups and emits the gains that become budgets. How to set: take the paper's grid result. Default/range: **Graph Cut**. Effect: Facility Location as `f₁` collapses the mixture by 15–19 points, because a sum-max lets one point represent a cluster, so gains spike then flatten and the Taylor-softmax hands nearly all budget to a handful of tasks.
- **f₂ (instance selection)** — Role: picks rows inside a group. How to set: by *per-group budget*, not by the headline. Default/range: **Facility Location** when `M' = M`; the optimum flips toward Graph Cut / Log-Det when few groups each receive a large budget. Effect: at the paper's smallest budget the recommended GC/FL pair was not the best cell — GC/GC and LOG/LOG beat it — so the recommendation is a larger-budget one.
- **λ (Graph Cut)** — Role: representation-versus-diversity trade-off. How to set: not swept by the paper. Default/range: **0.4** in all experiments. Effect: unmeasured.
- **M' (task budget)** — Role: how many groups survive. How to set: no rule exists; the Limitations section says the optimum depends on the language model, the total budget, and most of all the underlying dataset. Default/range: swept over {8, 16, 32, 64, 128, 256, 512, 1024, 1840}. Effect: baseline mixtures improve monotonically in `M'`; SMART mixtures peak at an intermediate `M'` and then decline.
- **N' (instance budget)** — Role: total rows kept. Default/range: 25K–400K, i.e. 0.14%–2.27% of the ground set. Effect: sets the per-group budget, which is the quantity that flips the `f₂` optimum.

## Validation checks
- **Ablate `f₁` before trusting any mixture.** It is cheap and the paper's own grid shows a 15–19 point swing between `f₁` choices; never accept a SMART mixture without having seen the `f₁`=FL control fail.
- **Report the realized per-group allocation next to the raw group shares and next to whatever hand-set proportions you are competing with.** If they are close, there is no experiment here.
- **Check each benchmark separately.** SMART's gain at small budgets was entirely MMLU; BBH moved the other way, and an average across benchmarks hides that.
- **Run the EPM and EM controls at the same budget.** EPM (proportional ≡ uniform random over the pool) and EM (equal rows per group) are each one line of code, and both beat SMART somewhere in the paper's own tables.

## Failure modes
- **Facility Location as `f₁` collapses the mixture.** The Discussion's mechanism: FL is a sum-max, one point suffices to represent a cluster, the first few gains are huge and the rest near zero. Diagnose by plotting the gain curve — a cliff means the allocation has degenerated.
- **BBH regresses at tight budgets.** SMART trails proportional mixing on BBH-full at the two smallest budgets and only turns positive at 100K; on BBH-Algorithmic at 50K the drop is 6.39 points. The low-budget gain is MMLU-only.
- **Single-run treatment against 3-run-averaged baselines.** The paper averages baselines over 3 finetuning seeds and does not say it does the same for SMART; 1–2 point gains under that asymmetry are not clearly outside seed noise.
- **The optimal `M'` is undiscoverable.** The Limitations section says so outright, and finding it costs one finetune per candidate `M'`.
- **The mixture is model-blind.** No LLM signal enters selection — the authors list this as a limitation, and it is why one mixture reused across three base models replicated on only one of them.

## Adaptation notes for instruction data selection
- **A source label is a free, reliable partition — but using it naively can reproduce the recipe you are trying to beat.** Published instruction mixtures are usually already source-stratified with hand-chosen proportions, which is structurally the FLANv2-mix baseline SMART compares against — and that baseline beat SMART at the smallest budget tested. "Stratify by source and pick per-source weights" is then a proposal to re-derive the incumbent; beating uniform random with it reads as "reproduced the baseline", not "found a win". Stage 1 therefore has the least headroom and Stage 2 the most: the incumbent fixes the proportions but samples **randomly within** each source, so run Stage 2 at that existing allocation before touching the allocation — it isolates one variable and keeps the control honest.
- **A handful of curated sources is a different problem from 1,840 auto-templated tasks.** SMART's redundancy was genuine and findable — top-ranked tasks were NLI/QA/summarization, bottom-ranked were program-execution variants. A cosine matrix over already-distinct sources has almost none, and the `1 +` floor bounds how far the reweighting can move.
- **"Concentrate, don't spread" does not license dropping sources.** The finding is that a redundant task set collapses to ~16 representatives — a 115x reduction of a redundant set. Already-distinct sources are past that collapse. SMART also selects by *embedding similarity between tasks*, never by relevance to the evaluation, so it cannot justify pruning a category the benchmarks do not score.
- **Add a token constraint the paper had no need for.** FLAN rows are short and uniform; instruction pools are not, and prompt-only cosine is blind to response length. An equal-row subset can carry several times the training tokens of a random one, changing the effective LR schedule and the wall clock of the run being measured.
- **Multi-turn rows break the "one prompt per row" abstraction.** Decide once whether to embed the first user turn or the concatenation, and apply it uniformly across sources.
- **Watch the smallest source that maps to a benchmark you are scored on.** A similarity-driven reweighting has no reason to protect it.

## Implementation notes
- **Embeddings: one cached forward pass per row.** Cost is linear and paid once; the vectors are reused by both stages and by every later iteration. Storage is `hidden_size` floats per row.
- **Stage 1 is essentially free.** The task kernel is M×M, so the greedy over groups costs nothing — which also means the grid over `f₁` is free: run all three.
- **Stage 2 is quadratic in group size and holds the whole cost.** A dense within-group similarity matrix is `N_b²` entries, and naive greedy is `O(N'_j · N_b)` gain evaluations with each Facility-Location evaluation touching the entire ground set. For a large group the dense matrix should never be materialized.
- **Mitigations, ordered by what each gives up.** *Stochastic greedy* (Mirzasoleiman et al. 2015) samples `(N_b/b)·ln(1/ε)` candidates per step instead of all of them, weakening the guarantee from `(1−1/e)` to `(1−1/e−ε)` — the cheapest principled fix. *Subsampling the ground set* `V` inside FL's `Σ_{i∈V}` is an unbiased estimate up to a constant factor, which is all greedy needs since it only compares gains; combined with stochastic greedy the whole thing becomes batched matmuls. *Lazy/accelerated greedy* (Minoux 2005 — the paper's own recommendation, implemented in SUBMODLIB) gives typical 10–100x speedups on FL by cutting the number of evaluations, not the cost of one, so it stacks with the others. *Bucketing by k-means then selecting inside buckets* turns `N_b·b` into roughly `N_b·b/B²` but pre-decides the covering, a real loss for FL specifically. *Downsampling the candidate set first* is linear and has the fewest moving parts.
- **Training compute the paper reports**: 7B models, 1 epoch, lr 2e-5 (Llama-2, Falcon) / 5e-6 (Mistral), batch 64, weight decay 0.1, cosine decay with 1% linear warmup, 8× A100-80GB, FlashAttention.

## Evidence from the paper
- On Llama-2-7B over FLAN 2022, SMART beat both proportional mixing and equal-per-task mixing on the MMLU+BBH weighted average at every budget from 25K to 400K, and beat the published hand-tuned FLANv2 weights at every budget except the smallest.
- The gain is not uniform across benchmarks: it is MMLU-driven, and BBH regressed against proportional mixing at the two smallest budgets.
- `f₁` matters far more than `f₂`. Graph Cut as `f₁` is the paper's clearest hyperparameter result; Facility Location as `f₁` collapsed the mixture by 15–19 points.
- The `f₂` optimum depends on the per-group budget: representation (Facility Location) wins when many groups each get little, diversity (Graph Cut, Log-Determinant) wins when few groups each get a lot.
- Baseline mixtures improve monotonically as tasks are added, with diminishing returns; SMART mixtures peak at an intermediate `M'` and then decline. The paper's quantitative claim: "close to **97%** of performance achievable by using the entire FLAN collection can be attained with just a subset of **16 representative tasks** alone with `N' = 200000`", concluding that in a low-budget setting, splitting the budget among a small subset of representative tasks beats dividing it among all tasks. Two caveats travel with it: the task-scaling curves are Figure 1 only and are not tabulated anywhere, so "16 tasks" and "97%" are the only numbers on that axis stated as text and the peak's location per `N'` is not readable; and 16 tasks at `N'=200,000` is 12,500 rows per task, which by the paper's own mechanism is exactly the regime where the representation-versus-diversity optimum flips.
- Replication is weak. The effect is clean and monotone on Llama-2-7B only; on Mistral-7B it is within ±0.7 at every budget, and on Falcon-7B it is large but rests on a baseline that itself moves non-monotonically.

## Source paper
- **Title**: SMART: Submodular Data Mixture Strategy for Instruction Tuning
- **Authors**: H S V N S Kowndinya Renduchintala, Sumit Bhatia (Adobe Research India), Ganesh Ramakrishnan (IIT Bombay)
- **Year**: 2024 (v1 2024-03-13; v3 2024-07-13 — v3 read)
- **Venue**: not stated on the arXiv abs page (cs.CL / cs.AI / cs.LG)
- **Paper ID**: arxiv-2403.08370v3
- **URL**: https://arxiv.org/abs/2403.08370
- **Full text read**: https://arxiv.org/html/2403.08370v3
- **Code**: https://github.com/kowndinya-renduchintala/SMART (not reachable from this container)
- **Library used**: SUBMODLIB (Kaushal et al. 2022)
