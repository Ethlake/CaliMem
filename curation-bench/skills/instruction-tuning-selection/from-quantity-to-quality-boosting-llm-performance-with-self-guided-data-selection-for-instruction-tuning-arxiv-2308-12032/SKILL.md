# From Quantity to Quality: Boosting LLM Performance with Self-Guided Data Selection for Instruction Tuning

## One-line decision
Use IFD when you want one cached quality score per row computed by the model you are about to train and can pay a single two-pass sweep over the pool; do not make it your primary selector if MMLU or math is your headline metric, because MMLU falls in almost every measured cell at 7B-or-smaller and the paper's own sub-category analysis reports losses on Math and Coding.

## Skill metadata
- **Skill type**: per-row quality scoring from the ratio of conditioned to unconditioned response loss
- **Paper kind**: operational-method
- **Actionability**: high — two floats per row from one sweep, reusable at any budget and any threshold
- **Evidence quality**: full_paper

## Goal
Score every row by how much its instruction actually lowers the model's loss on its own response, discard rows where the instruction does not help at all, and train on the rows where the instruction helps least among those that it helps.

## Problem signature
- Modality: text `(instruction, response)` pairs; the metric needs the response tokens isolable from the prompt tokens.
- Data state: unlabelled pool, no ratings, no judge. The scorer is the base LM itself.
- Model requirement: a causal LM you can get per-token logits from, in eval mode. Models tested: **LLaMA-7B, LLaMA2-7B, LLaMA2-13B** — nothing below 7B is measured anywhere.
- Pools tested: **52,002** rows (Alpaca) and **63,655** (WizardLM after filtering). Both are single-source, single-turn, English and chat-style — the paper shows IFD ordering rows *within* one homogeneous corpus, never across heterogeneous sources.
- Budgets validated: **5, 10, 15, 20%** (Alpaca) and **10, 20, 30, 40%** (WizardLM). Appendix G.2 recommends the top 10% as "a safe and reasonable choice", stated for 52K-scale pools, while also calling the optimal amount "under-exploring".
- **Pool size is not varied.** The paper sweeps budget, scorer and pre-experience; it runs one pool size per corpus and makes no claim about what happens as the pool grows.
- Metrics: the Open LLM Leaderboard (ARC, HellaSwag, MMLU, TruthfulQA), AlpacaEval, pairwise GPT-4/ChatGPT winning scores over five test sets, and a 100-case human evaluation. **GSM8K, MATH, BBH and IFEval are never measured.**

## Use when
- You need a dense, per-row, continuous score so you can slide the budget without re-scoring.
- The score must come from the target model family — IFD is explicitly model-specific.
- You have already run a cheap pass (dedup, source filtering) and need a quality ordering inside what survives, and you want that ordering as a reusable artifact: two floats per row, computed once, valid for every later selection as long as the scoring model, template and truncation length do not change.

## Do not use when
- Your metric is MMLU at 7B or smaller. It fell at both 7B scales in this paper's own tables and only rose at 13B.
- Your metric is math or code. Appendix C: "exceptions are observed in the Math and Coding categories"; the WizardLM cherry model also underperforms on "Math, Code, Complex Format, and Counterfactual".
- You intend to select the global top ~1%. Every budget the paper validated is 5% or larger.
- You plan to score with an already-instruction-tuned model. Using the fully-trained model as the scorer drives the winning scores to about 1.0 at every budget — the method simply stops working.

## Required inputs
- **pool**: rows reducible to a `(Q, A)` pair — everything before the final assistant message, and that message's content.
- **base_model**: a base checkpoint, not instruction-tuned, in eval mode, returning logits.
- **tokenizer + fixed prompt template**: one template, frozen for the whole sweep. IFD values are comparable only within a single (model, template, tokenizer) convention.
- **max_length**: a token cap applied to both passes. Reference code default 1024; the Alpaca script used 512.

## Optional inputs
- **pre-experienced model**: the base model LoRA- or full-SFT'd on ~1,000 clustered rows for 1 epoch. Optional because §4.4 computes IFD directly on raw base models and still wins.
- **a stratification key** (source, language, length decile) if you intend to rank within strata rather than globally.
- **response token counts**, cached in the same sweep, so the length-bias check costs nothing extra.

## Outputs
- **a score cache**: `{id, s_cond, s_dir, n_tokens_A, truncated_flag}` per row — the durable artifact, and the reason the sweep is paid once.
- **the IFD ratio** and a keep/drop flag at the threshold of 1.
- **a full ranking**, which supports any budget and any threshold without re-scoring.

## Assumptions and prerequisites
- The `1/N` factors cancel only if the response token count is identical in both passes. If they diverge, the ratio is meaningless.
- The scorer must be a base model. The metric measures how much *unfamiliar* context the instruction supplies, and a model already tuned on this distribution has none to gain.
- IFD orders rows inside one convention and one corpus; nothing establishes that values are calibrated across sources or languages. Being a ratio of two mean losses, it also inherits the tokenizer's behaviour on scripts and formats the base model handles poorly.

## Procedure
1. **Build `(Q, A)` from the messages**
   Action: `Q` is the chat template applied to every message before the final assistant message; `A` is the content of that final message.
   Why: The metric is defined on exactly one conditioned span, so the split has to be unambiguous.
   Note: For multi-turn rows this puts the earlier assistant turns inside `Q`, not `A`. Do not concatenate all assistant turns into `A` — the direct pass would then score a text with the user turns excised, which is not the quantity the paper defines.
2. **(Optional) Build the pre-experienced model**
   Action: Embed each row's `Q` with the base model and mean-pool the last hidden states (Eqs. 1–2); run `KMeans(n_clusters=100, random_state=0)`; take 10 rows per cluster; SFT the base model on those 1,000 rows for **1 epoch**.
   Why: §2.1's "Learning from Brief Experience" — a lightly experienced model is meant to judge instruction difficulty better than a raw one.
   Note: The repo does not sample uniformly inside a cluster; it takes rows whose perplexity lies between the 25th and 75th percentile (`low_th=25, up_th=75`). Skip this on the first attempt — §4.3.1 shows 0 pre-experience rows is worst but still beats full-data training, 300 gives a "distinct performance gain", and beyond 300 nothing more. Building it costs minutes but invalidates the whole cached sweep if changed later.
3. **Pass 1 — Conditioned Answer Score `s(A|Q)`**
   Action: One forward pass over `template(Q) + A` with the loss taken over the `A` tokens only: tokenize the concatenation, mask the first `n_q` label positions to `-100`, and read the mean loss.
   Why: Eq. 3, `L(A|Q) = -(1/N) Σ_i log P(w_i^A | Q, w_1^A .. w_{i-1}^A ; θ)` — how hard the response is *given* its instruction.
   Note: `N` is the number of response tokens; the paper says "words" but the implementation uses tokens.
4. **Pass 2 — Direct Answer Score `s(A)`**
   Action: A second forward pass over the response **alone** — no instruction, no template — capped at `L - n_q + 1` tokens so the two passes cover the same span.
   Why: Eq. 4 is the same quantity with the conditioning prefix removed, so the ratio isolates the instruction's contribution.
   Note: Two conventions exist in released code — one encodes bare `A`, the other encodes `"### Response:" + A` and slices out the `A` span. Pick one and freeze it; the ratio is comparable only within a convention.
5. **Compute IFD**
   Action: `IFD(Q,A) = s(A|Q) / s(A)` (Eq. 5).
   Why: Dividing out the response's intrinsic difficulty is what separates this from plain perplexity — and the ablation shows the denominator is the whole method.
   Note: The prose in §2.2 states the ratio the other way round; Equation 5 and the reference implementation are authoritative. A sibling paper defines IFD as `PPL(A|Q)/PPL(A) = exp(s(A|Q) - s(A))`, which is **not** a monotone transform of the loss ratio and gives a different top-k. Choose one, record it, keep it fixed.
6. **Filter, then select**
   Action: Drop rows with IFD above 1, then sort the survivors **descending** and take the top `k`.
   Why: An IFD above 1 means the instruction made the response *harder* to predict — §2.2 calls this "a misalignment". Among the rest, high IFD means the instruction helped least, i.e. the row is hardest to follow.
   Note: Implementations disagree on whether the boundary is `> 1` or `>= 1`; it is a measure-zero difference, so pick one. Measure the discard rate on your own pool before trusting the threshold — it was never characterised outside these two corpora.
7. **Cache and reuse**
   Action: Persist `{id, s_cond, s_dir, n_tokens_A, truncated_flag}`.
   Why: Every later selection re-slices this file; you never pay for scoring twice.
   Note: The cache is invalidated by any change to the scoring model, the template, or the truncation length. Freeze all three at the first sweep.

## Parameters to set
- **selection_ratio** — Role: fraction of the scored pool kept. How to set: stay inside the validated band. Default/range: 5–20% (Alpaca) and 10–40% (WizardLM); Appendix G.2 suggests the top 10% for 52K-scale pools. Effect: untested below 5%, and the paper explicitly says the optimum depends on the score distribution and the pool size.
- **ifd_threshold** — Role: hard drop of misaligned pairs. How to set: leave at the definitional value. Default/range: 1.0, strictly. Effect: measure the discard rate on your pool first; a large discard fraction means the two passes are misaligned, not that the data is bad.
- **max_length** — Role: token cap on both passes. How to set: high enough to cover your response length distribution, and recorded. Default/range: 1024 in the repo, 512 in the Alpaca script. Effect: severe — the reference implementation *skips* rows that exceed it rather than truncating them (`## Failure modes`).
- **n_pre_experience** — Role: rows used to build the pre-experienced model. How to set: 0 is a legitimate default. Default/range: 1,000 (100 clusters x 10); §4.3.1 sweeps 0 / 100 / 300 / more. Effect: 0 is worst but still beats full-data training; the gain saturates by 300.
- **scorer_model** — Role: which model computes IFD. How to set: the base checkpoint of the model you will train. Default/range: base only. Effect: an instruction-tuned scorer flattens the winning scores to about 1.0 — the method stops working entirely.

## Validation checks
- `n_response_tokens` must be identical between the two passes for every row. Assert it and drop rows where it differs; if the counts diverge the `1/N` factors do not cancel.
- Distribution sanity: the median IFD should sit well below 1. Report the fraction with `IFD >= 1` (dropped) and the fraction with `IFD <= 0.1`; both being large means the passes are misaligned.
- Reproduce the paper's own negative control before trusting the metric: rank by `s(A|Q)` alone on a sample and confirm the top of that ranking differs from the top of the IFD ranking — if they agree, the denominator is doing nothing and you have a bug. Then spot-check top- and bottom-IFD rows by hand; §4.2.4 / Appendix F say high-IFD should look like "write story", "generate list", "explain concept" and low-IFD like rule-following edits and reproduced known text.
- Sanity floor: if the IFD selection does not beat a uniform random draw of the same size on most of your benchmarks, stop — the score is not transferring to your model scale.

## Failure modes
- **The reference implementation silently deletes long rows.** `data_by_IFD.py` does `continue` when `max_length - instruct_len <= 0` or `instruct_len + len_A > max_length`, so at the default cap every long row gets no score at all — and on a heterogeneous pool the missing rows are concentrated in the long-form sources. Port it as truncation with a recorded flag, never as a skip. In the same family: the `try/except` in `data_analysis.py` returns `(0, 0)` on any exception and writes the row with zeros, which propagate into `0/0`.
- **Two incompatible IFD definitions are in circulation** — loss ratio versus perplexity ratio — and mixing them across runs invalidates the cache. The template is equally load-bearing: §4.4 changed it and dropped the pre-experienced stage in the same step without separating the two effects.
- **An instruction-tuned scorer fails**, driving the winning scores to about 1.0. Use the base checkpoint.
- **The top of the ranking abuts the discard region.** Rows just under `IFD = 1` are, by the paper's own argument, the ones where the instruction *nearly* fails to help. A very tight budget selects exactly there, and the paper only ever selected the top 5% and above.
- **The score has only been characterised as a ranking over a whole pool at a loose cut, never at its thin head.** Appendix G.2 says the optimal amount is "under-exploring" and depends on "the absolute values of the IFD scores, the distribution of hard examples, and the number of data in original datasets" — so a top-`k`% rule of thumb established on one pool is not a claim about the tail of another.
- **IFD is only shown to order rows within one homogeneous corpus.** Every result comes from a single-source, single-turn, English pool. Nothing establishes that IFD values are calibrated *across* sources, so a global ranking over a heterogeneous pool is an untested use.
- **Plain perplexity is a trap.** Selecting on the conditioned loss alone scored below random *and* below the full-data baseline in this paper's ablation. If you are short on time, random beats a perplexity filter.

## Adaptation notes for instruction data selection
- **Length bias is the failure mode to name.** IFD normalises both passes by the same `N`, so the naive `1/N` cancels and IFD is not length-*proportional*. The residual dependence is subtler and one-directional: the instruction's information is concentrated in the first response tokens, so as `N` grows the response's own prefix supplies most of the context, `s(A|Q) → s(A)`, and **IFD drifts upward toward 1 with length**. Top-IFD selection therefore over-picks long responses. At the other extreme, very short responses give both scores from a handful of positions, so the ratio is high-variance and one surprising token can throw a short row to the top. Expect the head of the ranking to be polluted from both ends.
- **Measure that, do not assume it.** On a few thousand random rows compute Spearman ρ between IFD and response token count, plus the per-source mean IFD, and report both before any selection. If `|ρ| > 0.3`, rank inside length deciles and take the top-k from each, or rank within source. This costs minutes and is the difference between a quality score and a length score.
- **Row budget is not token budget.** If length bias doubles the selected median response length, a fixed row budget is roughly double the training tokens of a random draw at fixed LR and epochs. That changes the optimisation problem, not just the data. Log the selected token count, or hold tokens fixed and let the row count float.
- **The bias points at the category the method handles worst.** Long-form math sources are exactly what length bias over-picks, and Appendix C says the method loses on Math and Coding. That interaction is a property of heterogeneous pools and is not in the paper.
- **IFD has no notion of "on-benchmark".** Safety and refusal data is precisely the case where the instruction predicts the response poorly, so IFD will rank it high even when no benchmark measures it. Apply a source filter *before* scoring, not after.
- **Non-English rows are not calibrated**: `s(A)` for a base model on a low-resource language is high for reasons unrelated to instruction difficulty, so score per-language and rank within language, or exclude. Multi-turn rows likewise need an explicit rule (Procedure step 1), and the cheapest correct option is to keep them out of the sweep.

## Implementation notes
- **The scaling rule is two forward passes per row and no backward pass.** Pass 1 covers `Q + A`, pass 2 covers `A` alone, so the cost is roughly `len(Q) + 2·len(A)` token-forwards per row, and forward FLOPs are about `2 · P · T` for `P` parameters and `T` token-forwards. Nothing is sampled and nothing is trained.
- **The paper reports no GPU-hours and no wall-clock for computing IFD anywhere.** A sibling study later measured the same computation at 161 minutes for a 7B model over 52,002 short Alpaca rows on unstated hardware — which works out to roughly a tenth of an A100's dense bf16 peak, consistent with a reference loop that runs at **batch size 1** with a Python `for` loop and a per-row file append. Batch it and bucket by length before extrapolating from that figure.
- **Two ways to keep the sweep a genuine one-pass cost.** Either score a uniform subsample sized so that your budget lands inside the validated 5–15% band — which also puts the selection ratio back in the tested regime — or run the full sweep once, offline, and treat the score file as permanent infrastructure.
- **What it buys**: two float32 and a token count per row, a small file even at million-row scale, reusable by every later selection at any budget and any threshold at zero marginal cost — provided the scoring model, the template and the truncation length never change.

## Evidence from the paper
- Every result is a 7B or 13B LLaMA-family model fine-tuned on a 52K-row or 64K-row single-source pool at a 5–40% budget, scored on the Open LLM Leaderboard plus AlpacaEval and pairwise judge comparisons.
- **The headline holds at very small budgets.** A 5% selection beat full-data training on the leaderboard average, the pairwise winning scores against the full-data model were above 1 at 5, 10 and 15%, and a 100-case human evaluation went 49 wins / 25 ties / 26 losses in the 5% model's favour.
- **The denominator is what makes the metric work.** In the paper's own ablation, selecting on the conditioned answer loss alone — plain response perplexity — scored below random *and* below the full-data baseline. Low-IFD selection and a diversity baseline also lost to high-IFD selection.
- **MMLU is the consistent casualty at small scale.** It dropped by several points at 5% on both LLaMA-7B and LLaMA2-7B and only rose at 13B. Pooling this paper's tables with Superfiltering's, MMLU falls in 10 of the 11 measured cells at 7B-or-smaller and rises in 9 of 9 at 13B. The two benchmarks that reliably improve — ARC and HellaSwag — are not closed-form reasoning tasks.
- **The method loses on specific capabilities**: Appendix C reports "exceptions are observed in the Math and Coding categories", and the WizardLM cherry model underperforms on "Math, Code, Complex Format, and Counterfactual".
- **The pre-experienced stage is close to optional.** IFD computed on a raw base model still beat full-data training; zero pre-experience rows is the worst setting but still wins at 10%, the gain saturates by 300 rows, and which 1,000 rows are chosen barely matters. What is *not* optional is the scorer being a base model — substituting the fully-trained instruction-tuned model flattens the winning scores to about 1.0 at every budget.

## Source paper
- **Title**: From Quantity to Quality: Boosting LLM Performance with Self-Guided Data Selection for Instruction Tuning
- **Year**: 2024 (v5, 06 Apr 2024)
- **Venue**: NAACL 2024. **Paper ID**: arxiv-2308.12032v5
- **URL**: https://arxiv.org/abs/2308.12032 — **full text read** at https://arxiv.org/html/2308.12032v5
- **Code read**: https://github.com/tianyi-lab/Cherry_LLM (`cherry_seletion/data_by_IFD.py`, `cherry_seletion/data_by_cluster.py`, `scripts/*.sh`)
