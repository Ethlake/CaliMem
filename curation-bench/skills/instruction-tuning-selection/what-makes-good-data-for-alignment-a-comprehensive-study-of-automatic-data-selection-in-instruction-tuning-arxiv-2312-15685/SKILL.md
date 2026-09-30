# What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning

## One-line decision
Use DEITA when a graded LLM judge is affordable on a small seed set and you want complexity, quality and diversity treated as three separable axes; do not reach for it when neither the judge nor the released scorer checkpoints are obtainable, and read its central negative result first — on the paper's *lower-quality* multi-source pool every judge-free criterion it tested lost to random selection.

## Skill metadata
- **Skill type**: judge-scoring — two scorers distilled from an LLM judge, multiplied into one rank, then a greedy diversity filter over the sorted pool
- **Paper kind**: empirical-study (three controlled single-dimension studies, then one method assembled from the winners)
- **Actionability**: low without a graded judge — the scoring half supplies the sort order the diversity half consumes, and the paper never measures the diversity half on any other sort order
- **Evidence quality**: full_paper

## Goal
Select a few thousand instruction-tuning rows that are simultaneously complex, high-quality and non-redundant, by distilling an LLM judge's *relative* judgements of complexity and quality into two local 7B scorers, multiplying the two scores, and walking the sorted pool while rejecting near-duplicates by embedding distance.

## Problem signature
- Modality: instruction-response pairs; multi-turn handled by scoring each turn and summing.
- Data state: unlabelled pool, but a **graded external judge is assumed available** for a 2K seed set, and an evolution API is assumed available to mutate that seed.
- Scale regime tested: two pools of deliberately different composition — `X_sota` = 300K of chat-distillation data (ShareGPT + UltraChat + WizardLM) and `X_base` = 100K of heterogeneous mixed-quality data (Alpaca + Dolly + OAssit + FLAN 2022). Budgets 6K and 10K, i.e. **2.0% and 3.3%** on `X_sota`, 6% on `X_base`.
- Model requirement: `gpt-3.5-turbo-0613` for the seed, LLaMA-1 **7B** ×2 as trained scorers, LLaMA-1 **13B** as the sentence encoder, and a 7B/13B student.
- Paper's regime: students are LLaMA-1-13B, LLaMA-2-13B and Mistral-7B — the smallest component anywhere is 7B, and student size is never varied, so no size trend exists to extrapolate from. Metrics are MT-Bench and AlpacaEval (both GPT-4-judged) plus the Open LLM Leaderboard's ARC/HellaSwag/MMLU/TruthfulQA. GSM8K, MATH, BBH and IFEval never appear. Pool growth is not studied; pool *quality* is.

## Use when
- You have a graded LLM judge, and the pool is far too large to call it per row — this is the case DEITA is built for. Its judge cost scales with the **seed set**, not the pool: 2K seeds × M=5 evolutions, scored once. That is a real structural advantage over per-row judging.
- You want per-dimension diagnosis rather than one opaque quality score. The three studies are separate controlled experiments with a shared budget and backbone, so the dimensions can be read independently.
- Your pool is mixed-quality. The quality dimension moved the lower-quality pool roughly twice as far as the higher-quality one, and the authors state quality matters most "when working with data pools that have a substantial number of low-quality examples".

## Do not use when
- You have no graded judge and cannot fetch the released scorer checkpoints. Procedure steps 1–3 require the judge; steps 4–5 require what those steps produce.
- Your evaluation is closed-form benchmarks. The headline metrics are GPT-4-judged, and the paper never runs GSM8K, MATH, BBH or IFEval.
- You intend to substitute IFD or perplexity for the evol score. That substitution is measured, on the mixed-quality pool, and it is catastrophic: IFD 2.46 and Perplexity 1.89 against random's 4.93 MT-Bench.
- Your budget is well under 2% of the pool. The tested cells are 2.0% and 3.3%; the only claim near 1% is prose attached to a rendered figure.

## Required inputs
- **pool**: instruction-response pairs.
- **judge**: `gpt-3.5-turbo-0613`, for evolution *and* for rank-and-score.
- **seed dataset**: 2,000 examples randomly sampled from Alpaca, used unchanged for both scorers throughout the paper.
- **two scorers**: LLaMA-1 7B fine-tuned on the seed scores — one predicts complexity from the instruction, one predicts quality from the (instruction, response) pair.
- **encoder**: LLaMA-1 13B hidden states for the `Repr Filter`. Appendix C.1 also tries E5-Large-V2 with token-embedding averaging.

## Optional inputs
- **an alternative sentence encoder** for the diversity filter — but the paper prefers the model you are about to train over a stronger dedicated embedder.
- **group or source labels**, to inspect what a `c*q` sort keeps; the method itself has no balance constraint and the paper never inspects composition.
- **the released checkpoints**, which remove the judge-dependent steps entirely if they can be fetched.

## Outputs
- **two per-row scores** — complexity `c` and quality `q` — and their product `s = c*q` as the ranking key.
- **the selected subset** at budget `m`, after the near-duplicate walk.
- **the filter's accept rate**, the diagnostic for whether the diversity half did anything at all.

## Assumptions and prerequisites
- The judge cost scales with the seed set rather than the pool; that bounded bill is the design's structural claim.
- Ranking several variants of one instruction inside a single prompt beats per-row absolute scoring. Appendix B is the argument — direct scoring "tends to assign similar and excessively high scores" — and the Direct Scoring baseline is the control.
- The pool is mixed-quality enough for a quality dimension to have something to find.
- Multi-turn rows are handled by scoring each turn and summing, which is a length bonus by construction.

## Procedure
1. **Evolve the seed for complexity, then rank-and-score the variants in one call**
   Action: Apply WizardLM's In-Depth Evolving Prompt to each of the 2K seed instructions for `M = 5` iterations, giving 6 variants; put all 6 into a single judge prompt — "Ranking the following questions according to the difficulty and complexity. Score 1-5. You can give a score of 6 if the question is too complex for you to answer it", output format `[1] Score: 1`.
   Why: Relative ranking within one prompt is the paper's central claim over direct per-row scoring, which compresses everything into a narrow high band.
   Note: The four printed operators are adding constraints, deepening, concretizing, increasing reasoning steps, each rewrite capped at "add 10 to 20 words". The printed template lists only five instruction slots `[1]`–`[5]` although six variants are produced — the discrepancy is in the paper as printed.
2. **Repeat the loop for quality**
   Action: Same seed, same `M = 5`, with operators enhancing helpfulness, augmenting relevance, enriching depth, fostering creativity, supplying additional details; score each response 1–5 "with 6 reserved for responses that are already very well written and cannot be improved further".
   Why: Quality is judged on the (instruction, response) pair, a different object from complexity's instruction-only view.
   Note: Judged on helpfulness, relevance, accuracy, depth, creativity and level of detail — a rubric that correlates with response length, which the results bear out.
3. **Train the two scorers, then score and sort the pool**
   Action: Fine-tune one LLaMA-1 7B to regress `c` from the instruction and a second to regress `q` from (instruction, response); run both over the pool, set `s := c * q`, sum over turns for multi-turn rows, and sort descending.
   Why: Two forward passes replace a per-row judge call, which is what makes the method affordable at pool scale.
   Note: No hyperparameters for the scorer training runs appear anywhere in the paper. The product is multiplicative and no additive or rank-fusion alternative is tested.
4. **Walk the sorted pool with the `Repr Filter`**
   Action: Start `S = {x*_0}`, the top-ranked row. For each next `x`, embed it, take the cosine distance `d` to its nearest neighbour in `S`, and add `x` if `d < τ` with τ = 0.9. Stop at budget `m`.
   Why: Redundancy is rejected greedily in score order, so the budget is spent on distinct rows rather than a cluster of near-identical top scorers.
   Note: Read that inequality carefully. Algorithm 1 line 8 and the §2.5 text both say `d < τ`, glossed as admitting a row "when the embedding distance between x_i and its nearest neighbour is smaller than a threshold" — which admits the *nearest* rows and rejects the *farthest*, the opposite of how a diversity filter is normally written. Reproduce it as printed, check the accept rate, and if it accepts essentially everything you have found the sign error rather than the method.
5. **Train the student**
   Action: Fine-tune on the selected rows; the paper's recipes are in Implementation notes.
   Why: The selection is only meaningful relative to the training configuration it was validated under.
   Note: The authors raised SFT to 6 epochs specifically "due to the use of significantly less training data" — a small selection evaluated at a default epoch count is not the configuration these numbers came from.

## Parameters to set
- **τ (Repr Filter threshold)** — Role: near-duplicate cutoff in the greedy walk. How to set: leave at the default unless you change encoder. Default/range: **0.9**; swept 0.8–0.9. Effect: with a model-based encoder the method is "robust across different thresholds, maintaining a substantial margin over the baseline"; with a semantic sentence encoder it "exhibits a significant decline with adjustments to τ". The swept values live in a rendered figure and are not recoverable.
- **encoder choice** — Role: what the distance is computed in. How to set: use the model you are about to train. Default/range: LLaMA-1 13B hidden states, versus E5-Large-V2. Effect: the model-based encoder won and was τ-robust; the authors speculate the training model's representation "also reflects certain characteristics of the data for subsequent instruction tuning".
- **M (evolution depth)** — Role: how many variants per seed the judge ranks together. Default/range: 5, giving 6 variants. Effect: not ablated.
- **seed size** — Role: sets the entire judge bill. Default/range: 2,000 rows for both scorers. Effect: not ablated.
- **score combination** — Role: how `c` and `q` fuse. Default/range: `s = c * q`, multiplicative. Effect: no alternative is tested, so the weighting between the two dimensions is fixed by construction.
- **budget m** — Role: rows kept. Default/range: 6K and 10K in all headline tables. Effect: 6K → 10K improved results on all three backbones, but the curve "initially shows an upward trend but eventually declines" and the turning point is only in a rendered figure.

## Validation checks
- **Run the mixed-quality control.** Any criterion adopted must be shown to beat random *on the pool you actually have*, not on a chat-distillation pool. The paper is itself the demonstration that a criterion can be slightly positive on one pool and far negative on another with everything else held fixed.
- **Check for a random baseline at matched size.** One headline row compares the method at 6K against random at 10K — a stronger claim, but it also means no matched-size random control is reported for that backbone.
- **Report per-source keep rates after selection.** A `c*q` sort with a near-duplicate filter has no balance constraint, and the paper never inspects the composition of what it selected.
- **Report the `Repr Filter` accept rate.** If `d < τ` at τ = 0.9 admits nearly every candidate, the filter is inert and the run is a pure top-k — a different experiment from the one being cited.
- **Correlate any quality-flavoured score against response length before attributing its gain to quality.** Response length alone came within 0.02 of the trained quality scorer on the mixed-quality pool.

## Failure modes
- **Perplexity selection is worse than useless.** 4.06 and 1.89 against random's 5.84 and 4.93 on the two pools. §2.3: "samples with large perplexity typically exhibit very short responses."
- **IFD collapses on a mixed-quality pool.** 2.46 against random's 4.93 — third-worst of everything tested, and the single most decision-relevant measurement here for anyone considering a loss-ratio score on a heterogeneous mixture.
- **A real LLM judge is not automatically better than random.** A per-row ChatGPT quality call scored 4.44 on the mixed-quality pool against random's 4.93 — below it. Having the judge is not sufficient; the rank-and-score framing is what the paper credits.
- **More selected data eventually hurts.** §3.3 reports the curve turns down, on a pool the authors call "relatively complex, diverse, and high-quality". The turning point is unreadable, so this is a direction with no coordinate.
- **The two headline dimensions are never separated from the judge.** Every winning cell depends on judge-derived labels; there is no ablation of evol complexity or evol quality with a different teacher, so nothing bounds how much of the gain is the *framing* versus the *teacher*.
- **The printed `Repr Filter` inequality is suspect.** See Procedure step 4.

## Adaptation notes for instruction data selection
- **A heterogeneous multi-source mixture is the low-quality-pool case, not the chat-distillation case.** Every cheap criterion that survived on the chat-distillation pool died on the mixed one. Read expectations against that column, not the flattering one.
- **Complexity is scored from the instruction alone**, so on a multi-source pool it drifts toward being a source classifier wherever instruction length and style track the source — a collinearity that did not exist in the single-generator pools it was validated on.
- **The multi-turn rule silently upweights whichever sources are multi-turn**, because scoring each turn and summing rewards turn count directly.
- **A `c*q` sort has no opinion about the evaluation.** Any share of the pool that your benchmarks do not measure is invisible to it, and there is no balance constraint anywhere in the method.
- **The one component that survives without a judge is the `Repr Filter` run on your own model's embeddings** — and Appendix C.1 argues for exactly that substitution, since the model-based encoder beat the dedicated sentence encoder and was τ-robust. **The caveat that must travel with it: in every DEITA experiment the filter walks a `c*q`-sorted pool, including the controlled diversity study, whose sub-pool was itself `c*q`-matched. The paper contains no measurement of this filter on any other sort order.** On an arbitrary sort key it is a generic greedy near-duplicate filter, not DEITA.
- **Explicitly not recommended: substituting IFD or perplexity for the evol score.** Both were measured on the pool most like a mixed mixture, at 2.46 and 1.89 against random's 4.93. This is the rare case where the substitution has already been run and the answer is known to be bad.
- **Copy the design, which is free.** Three single-variable experiments sharing one backbone and one budget are why the paper can say which dimension did what. Run one dimension at a time against a matched random control, on the real pool, at the real budget.

## Implementation notes
- **The judge bill scales with the seed set, not the pool.** From the stated seed of 2,000 and `M = 5`: roughly 10,000 evolution calls plus 2,000 rank-and-score calls per dimension, about 24,000 calls in total. The paper states neither a call count nor a dollar figure, so this is arithmetic from its own parameters — but the bounded, pool-independent cost is the design's genuine advantage over per-row judging.
- **Scorer training is two 7B fine-tunes on 2K labelled rows each.** No hyperparameters for these runs appear anywhere in the paper.
- **Given the scorers, selection is three forward passes per row** — complexity, quality, and one embedding pass — with no backward pass anywhere, all cacheable and reusable across budgets.
- **The diversity walk costs about `m × |S|` cosine similarities** against a growing accepted set, trivially batched on GPU and negligible beside the forward passes.
- **Student training compute the paper reports**: LLaMA-1-13B batch 128, 6 epochs, lr 1e-5, warm ratio 0.03; LLaMA-2-13B batch 128, 6 epochs, lr 2e-5, warm ratio 0.1; Mistral-7B batch 512, lr 2e-5, warm ratio 0.1, cosine. Max input length 2048, Vicuna template, DeepSpeed Zero-3 + FlashAttention-2, 4/8 A100 for 7B/13B.

## Evidence from the paper
- The contribution is as much the design as the method: three controlled single-dimension studies — complexity, quality, diversity — sharing one backbone and one budget, then one method assembled from the winner of each.
- The central negative finding is that criterion rankings flip with pool composition. On the chat-distillation pool nearly everything edged past random; on the mixed-quality pool most judge-free criteria *lost* to it, with IFD at 2.46 and perplexity at 1.89 against random's 4.93. Everything else was held fixed between those two columns.
- Having a real judge is not sufficient either: a per-row judge quality call also landed below random on the mixed-quality pool. The paper credits the rank-several-variants-in-one-prompt framing rather than the judge's presence.
- The assembled method beat random selection on every backbone and both budgets tested, on both GPT-4-judged metrics, and beat random even where random was given more rows.
- On closed-form leaderboard benchmarks the effect is inconsistent in size and, once, in sign — MMLU moved +13.25 on one backbone and +0.11 on the next, and TruthfulQA moved down on one backbone and up on two.
- Blind human evaluation on 100 prompts with four annotators put the selected-6K model at 34% win / 43% tie / 23% lose against a random 6K selection, and 12/77/11 against a 125K-row baseline model.
- **No full-data baseline number exists anywhere in the paper.** The only claim near a 1% budget is prose: "Deita achieves comparable results to using all the 300K training samples with only 3K samples, a 100x data reduction". The curve behind it is a rendered figure, so the 3K value, the full-pool value, and the location of the eventual decline are all unrecoverable.

## Source paper
- **Title**: What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning
- **Year**: 2023 (v1 2023-12-25); v2 2024-04-16
- **Venue**: ICLR 2024 (arXiv comments field: "ICLR2024 Camera Ready")
- **Paper ID**: arxiv-2312.15685v2
- **URL**: https://arxiv.org/abs/2312.15685
- **Full text read**: https://arxiv.org/html/2312.15685v2 (raw HTML fetched and tag-stripped locally; tables re-extracted row-by-row from the `<tr>` structure, not from a summarizer)
- **Released artifacts**: https://github.com/hkust-nlp/deita — "model checkpoints and data resources" per Footnote 1; whether the two scorers are among them is not spelled out in the text.
- **Companion cards**: `alpagasus-...-arxiv-2307-08701` (the other judge-scoring card; measured here at 5.61 against random's 5.84) · `from-quantity-to-quality-...-arxiv-2308-12032` (IFD, whose collapse on the mixed-quality pool is measured here) · `instag-...-arxiv-2308-07074` (Instag Complexity and Instag Diversity are baselines in two of the three studies)
