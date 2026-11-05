# Large-Scale Data Selection for Instruction Tuning

## One-line decision
Read this card before the others in this directory: it is the only study that evaluates instruction-tuning selection across a wide range of pool sizes, and it reports that most published methods lose to random selection at large scale — several getting *worse* as the pool grows — while one cheap embedding method improves with pool size.

## Skill metadata
- **Skill type**: targeted selection by cosine similarity in a cached, position-weighted embedding space
- **Paper kind**: empirical-study
- **Actionability**: high — one forward pass over the pool, cached and reusable; and the study's rankings are the reference prior for whether any costlier method is worth its compute
- **Evidence quality**: full_paper

## Goal
Select a fixed-size training subset from a very large instruction pool by embedding both the pool and a set of target-task examples with the hidden states of the model you are about to train, then keeping the pool points most similar to the targets.

## Problem signature
- Modality: text instruction-response pairs, prompts and responses both present.
- Data state: a large unlabelled pool, plus a small labelled set of examples drawn from the tasks you will be scored on.
- Model requirement: the model you intend to fine-tune, used only for forward passes. No separate scorer, no judge, no backward pass.
- Scale regime: pools up to **5.8M** rows, budgets from **10k to 2.5M**. Pool size is an explicit experimental axis here rather than a fixed setting — that is what makes this card the reference point for pool-scale questions.
- Models tested: **7B/8B-class only.** Nothing smaller is evaluated, so treat every ranking as a prior about methods rather than a prediction of scores at other model scales.
- Benchmarks: MMLU, GSM8k, BBH, TydiQA, HumanEval-Codex, Squad and AlpacaEval — seven in total, one of them GPT-4-judged and therefore not reproducible offline.
- **Two settings that are not the same experiment.** The single-task setting trains a *separate* model per benchmark, each with its whole budget selected for that one task, at a 10k budget — so its "Average" is an average across models, not one model's score across a suite. The multi-task setting trains one model on one selected set and scores it on all seven, at a 326k budget. Neither is a small multi-task budget, and that gap is the largest caveat on the card.
- **Noise asymmetry**: random baselines are the mean of three runs including reselection, while every non-random score is a single run. The comparison is noise-averaged on one side only.

## Use when
- The pool is far larger than the budget, and you hold examples that represent the tasks you will be evaluated on.
- You want a selection signal computed once and reused for every later selection.
- You are deciding whether a more expensive method — gradients, judges, trained scorers — is worth its cost. This paper is the reference point that says usually not.

## Do not use when
- You have no examples of the target tasks. This is a *targeted* method; with no query set there is nothing to be similar to.
- You cannot afford one forward pass over the pool. Then you are in prefilter-and-composition territory instead.
- Your evaluation is dominated by closed-form reasoning benchmarks and you are expecting the paper's headline average. That average is carried by the judged and extractive-QA benchmarks (`## Evidence from the paper`).

## Required inputs
- **pool**: the instruction rows, prompts and responses both.
- **query_set** `V`: labelled examples representing each target task. The paper uses existing validation sets. Both `V` and the pool are assumed to contain prompts *and* responses.
- **model**: the model that will be trained, used for forward passes only.

## Optional inputs
- **per-benchmark query weighting**: how many query points each target task contributes. Equal representation is the default; unequal weighting is how budget gets concentrated.
- **a truncation policy**, fixed and recorded before embedding — it changes the embeddings materially and re-embedding costs a full pass.
- **a provenance field**, which enables the cheapest possible sanity check on whether the selection did anything.

## Outputs
- **a cached embedding per pool row** — the durable artifact, reusable by every later selection and by every embedding-diversity method in this library.
- **the selected subset** at the requested budget.
- **per-query attribution**: which query point each selected row was matched to, which is what makes the round-robin auditable.

## Assumptions and prerequisites
- The query points must be formatted **as the benchmark is evaluated**, few-shot prompt included. For multiple-choice tasks the "response" is the answer as scored, which is not the same shape as a chat-formatted pool row — that mismatch is a real risk to similarity quality and must be checked, not assumed away.
- Position-weighted pooling makes an example's embedding dominated by its tail, so truncation policy is part of the method rather than a preprocessing detail.
- Selection compute and training compute are treated as separate budgets here; the paper's own efficiency caveat assumes they are fungible (`## Implementation notes`).

## Procedure
1. **Embed every pool row**
   Action: One forward pass; take the **last hidden layer** and reduce the token sequence to one vector by *position-weighted* mean pooling — token `i` of `L` gets weight `w_i = i / Σ_{j=1..L} j`, and the embedding is `Σ_i w_i · h_i`.
   Why: Later tokens get more weight than earlier ones, and that weighting is the entire difference between the winning method and the plain mean-pooled baseline — which is one of the methods that *degrades* as the pool grows.
   Note: Cache these vectors. They are reusable for every subsequent selection and for every diversity method that needs an embedding space.
2. **Embed the query set the same way**
   Action: Identical pooling over the labelled target-task examples.
   Why: Cosine similarity between two differently-pooled spaces is not measuring what you think it is.
   Note: This is also where the format mismatch bites — embed the query points in the form the benchmark scores, and inspect a few before committing.
3. **Score each pool row against each query point**
   Action: Cosine similarity between the pool embedding and each query embedding.
   Why: It is one matrix product against a small query matrix; the embeddings are the cost, not this step.
   Note: Keep the full pool-by-query score matrix if you can, because the next step is a scheduling decision over it that you may want to redo.
4. **Aggregate by round-robin, not by global top-k**
   Action: Iterate over the query points; on each pass add the highest-scoring not-yet-selected pool point for that query; repeat until the budget is filled.
   Why: A global top-k collapses onto whichever query point has the densest neighbourhood. Round-robin forces every target task to receive budget.
   Note: This step is where each benchmark's allocation is decided. Changing how many query points a benchmark contributes is the natural knob, and it is a stronger lever than anything else in the method.

## Parameters to set
- **query_set composition** — Role: decides which tasks the selection is aimed at. How to set: one group of query points per target benchmark. Default/range: equal representation. Effect: the strongest lever in the method — unequal weighting is how budget concentrates on the benchmarks that actually move.
- **pooling weights** — Role: position weighting inside an example. How to set: `w_i = i / Σ j` as published. Default/range: as published; the unweighted variant is a separate, worse method. Effect: dropping the weighting turns the winning method into one that degrades with pool size. Do not "simplify" it away.
- **truncation length** — Role: how much of a long example the embedding sees. How to set: fix and record it before the pass. Default/range: not swept in the paper. Effect: with position weighting, a long example's embedding is dominated by whatever survives truncation; changing it invalidates the whole cache.
- **budget** — Role: rows selected. How to set: whatever you can train on. Default/range: 10k in the single-task setting, 326k in the multi-task one. Effect: the two settings are not interchangeable, and the multi-task evidence exists only at the much larger budget.

## Validation checks
- Embeddings: dimension equals the model's hidden size; no NaNs; norms not collapsed to a constant.
- Position weights sum to 1 per example.
- Round-robin: confirm every query group actually contributed rows. If one benchmark's group contributed almost nothing, the aggregation silently degenerated into top-k and the method is not doing what the paper describes.
- Selected set: check its provenance histogram against the pool's. A selection that reproduces the pool's proportions is behaving like random and is not worth its compute.
- Run the random control at the same budget, and run it more than once. The paper's own random baselines are three-run means while its methods are single runs; reproducing that asymmetry hides the noise band you most need.

## Failure modes
- **Unweighted pooling.** The paper's own plain-embedding baseline is the unweighted variant, and it degrades as the pool grows. Dropping the position weighting converts a winning method into a losing one.
- **Global top-k instead of round-robin**, which collapses the whole budget onto one task.
- **A query set that is not the target.** Similarity to the wrong examples is a confident, expensive way to select the wrong data — and the format mismatch between benchmark-shaped and chat-shaped text is the most likely way to get there without noticing.
- **Reading the efficiency caveat as "the method fails at small budgets".** It is a FLOPs-fungibility argument, not a quality result (`## Implementation notes`).
- **Carrying the headline average across to a different benchmark suite.** The average win is unevenly distributed and is largely produced by benchmarks that are not closed-form reasoning tasks.
- **Assuming a 7B/8B ranking holds at other model scales.** It is untested below that class.

## Adaptation notes for instruction data selection
- **The query set is usually free.** Standard benchmarks ship examples that can serve directly as query points, and the design decision is how many points each benchmark contributes — that decision *is* the budget allocation across benchmarks, and it deserves more thought than any other parameter here.
- **Query points must be prompt+response, in evaluation format.** For multiple-choice benchmarks the "response" is the answer as it will be scored, which does not look like a chat-formatted pool row. Check the resulting nearest neighbours by hand before trusting the selection.
- **A provenance field gives a free partition and the cheapest possible sanity check.** Comparing the selection's source histogram against the pool's tells you in seconds whether the method is doing anything at all.
- **Truncation is a method parameter here, not a preprocessing detail.** With position-weighted pooling over a very long example, the embedding is dominated by its tail; fix and record a truncation length before embedding, because re-embedding costs a full pass over the pool.
- **The cached embeddings are the real deliverable.** They outlive this method: any clustering, deduplication, coverage or diversity selector in this library can consume the same matrix, so the pass is worth scheduling even if you end up selecting some other way.

## Implementation notes
- **One forward pass over the pool, no backward pass, results cached.** Cost scales linearly in rows and roughly with model size; the selection step itself is a cosine similarity against a small query matrix plus a round-robin, which is negligible beside the embedding pass.
- **Storage** is `rows x hidden_size` floats — a matrix, not a datastore. It is small enough to keep resident for the similarity step at most realistic pool sizes.
- **The paper's own reported figure**: indexing a 5.8M-row unfiltered mixture cost **87 H100 GPU-hours**. Rescaling that to another pool and model size is straightforward arithmetic but rests on assumptions about model size and hardware, so **time a few thousand rows first and extrapolate** rather than trusting a scaled figure.
- **The efficiency caveat that reads the wrong way if skimmed.** The paper says the extra compute of this method "does not pay off until we select relatively large datasets (roughly ≥326k)". That is a statement about *FLOPs efficiency* — whether the selection compute would have been better spent training on more data. It is **not** a claim that the method loses at small budgets. When the training budget is fixed and the selection compute is not fungible with it, the efficiency caveat does not bind and only the quality results do.
- **What the pass buys**: a vector per row that never needs recomputing, usable by this method, by every embedding-diversity method in this directory, and by any clustering analysis. It is the single precompute with the widest downstream reuse.

## Evidence from the paper
- The study spans pools up to 5.8M rows and budgets from 10k to 2.5M on 7B/8B-class models across seven benchmarks, in a single-task setting (one model per target task) and a multi-task setting (one model, all seven).
- **Most published selection methods lose to random at large pool scale, and several get worse as the pool grows.** Verbatim: "4 of the 7 methods we examine drop in performance as we increase the data pool they select over, even when selecting datasets of the same size." Perplexity-based selection, IFD and the unweighted-embedding baseline all degrade with pool size; selecting by length alone collapses and is the worst method tested.
- **One cheap representation-based method moves the other way.** RDS+ *improves* as the pool grows and "outperforms all other methods by at least 2 points on average" — from one forward pass per row, with no backward pass, no judge and no trained scorer.
- **Its advantage is uneven across benchmarks.** In the multi-task setting the average win over balanced random is carried by the judged and extractive-QA benchmarks; across the closed-form reasoning benchmarks it is roughly a wash and it is behind balanced random on one of them. The single best score on one reasoning benchmark in that comparison belongs to *unbalanced random*.
- **Random is a strong opponent.** Balanced random beat a published curated SFT recipe in the multi-task setting, and the comparison is noise-asymmetric — random baselines are three-run means while every method is a single run, so a one-point single-run win is weaker evidence than the reported comparison suggests.
- **Two design details are load-bearing rather than cosmetic.** Position-weighted pooling is the entire difference between the winning method and the unweighted baseline that degrades with pool size; and round-robin aggregation over query points, rather than a global top-k, is what keeps the budget from collapsing onto whichever query has the densest neighbourhood.
- **The largest single number in the paper is a single-task result.** The big jump on one math benchmark when selecting from the 5.8M pool comes from a model whose *entire* budget was selected for that one task. It is not a claim about one model scored across a suite, and it should never be quoted as one.

## Source paper
- **Title**: Large-Scale Data Selection for Instruction Tuning
- **Year**: 2025 (v1 Mar 3, v2 Jun 19)
- **Venue**: none stated on the arXiv page. **Paper ID**: arxiv-2503.01807
- **URL**: https://arxiv.org/abs/2503.01807
- **arXiv ID**: 2503.01807
