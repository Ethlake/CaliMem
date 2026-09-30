# Superfiltering: Weak-to-Strong Data Filtering for Fast Instruction-Tuning

## One-line decision
Use Superfiltering when you need IFD scores over a pool too large to sweep with your training model and a sub-200M LM is available offline; do not use it when the training model itself can afford the sweep, because the paper's own head-to-head shows the GPT-2 filter *losing* to same-model IFD at every budget (winning scores 0.853 / 0.761 / 0.927).

## Skill metadata
- **Skill type**: model-scoring — a weak pretrained LM computes the IFD ranking in place of the model being trained
- **Paper kind**: empirical-study (the finding is a consistency measurement; the method is one line on top of arxiv-2308.12032)
- **Actionability**: medium — the *cost* mechanism needs a sub-200M model that may not be on hand; the *free* finding (no pre-experienced model needed) applies unconditionally
- **Evidence quality**: full_paper

## Goal
Establish that the IFD ranking of an instruction pool is largely model-invariant, so a 124M model can stand in for the model you are training, and the scoring pass stops being the bottleneck.

## Problem signature
- Modality: text `(instruction, response)` pairs. Identical input contract to IFD.
- Data state: unlabelled pool. No judge, no reward model, no ratings.
- Scale regime tested: Alpaca 52,000 · Alpaca-GPT4 52,000 · WizardLM-70K, all single-generator English chat. Budgets 5%, 10%, 15%, plus 2% for the diversity variant.
- Model requirement: any pretrained causal LM as filter — **no fine-tuning of the filter, no held-out set**. Filters tested span GPT-2 (124M) to LLaMA2-7B; every student is LLaMA2-7B or 13B, so **no student below 7B appears anywhere**.
- Evaluation: ARC, HellaSwag, MMLU, TruthfulQA, plus AlpacaEval and GPT-4 pairwise judging. No GSM8K, MATH, BBH, or IFEval. Pool growth is not studied — there is no scaling curve in pool size, and the Limitations section notes only 3 datasets and 2 base models were used.

## Use when
- The pool is large enough that scoring with the training model exceeds your budget, and a GPT-2-scale model is available.
- You want to justify dropping the pre-experienced-model stage of Cherry-LLM. §6.1: "pre-trained weak models are naturally effectively capable of acting as proxies ... These models do not necessitate fine-tuning on specific datasets." This part is free and costs nothing to adopt.
- You want a cheap dataset-quality read: §6.2 uses the IFD distribution shape itself (violin plots) to compare datasets — a wide lower tail means many low-quality rows. Applicable per-source at no extra cost once the scores exist.

## Do not use when
- You can afford the training model's own sweep. The paper's head-to-head puts the weak filter at 0.853 / 0.761 / 0.927 against same-model IFD at 5%, 10% and 15%, and states plainly that same-model IFD is the only method that outperforms Superfiltering.
- Your intended filter is around 1B. GPT-NEO (1.3B) is one of the tested filters and costs roughly what sweeping with a 1B training model costs — no saving, and the paper shows a mismatched filter is worse than a matched one.
- Your budget is far below 5%. The tail agreement is the weak point — see `## Failure modes`.
- Your pool is multilingual or heavily non-prose. All three tested pools are English chat text; nothing in the paper touches multilingual, math notation, or code-heavy data.

## Required inputs
- **pool**: rows reducible to `(Q, A)`.
- **filter_model**: a pretrained causal LM, used raw. Tested: GPT-2 (124M), GPT-2-large (774M), GPT-2-XL (1.5B), GPT-NEO (1.3B), LLaMA2-7B. Headline configuration is **GPT-2, 124M**.
- **tokenizer of the filter model** — note this differs from the student's tokenizer; see the adaptation notes.
- **prompt template**: the released repo's default is `prompt='none'`, i.e. `"{instruction}\n{input}\n"` — no Alpaca preamble at all.
- **max_length**: repo default 1024. For GPT-2 this is also a hard architectural ceiling.

## Optional inputs
- **sentence embeddings** (`sentence-transformers/all-MiniLM-L6-v2`, ~80M) and a Facility Location implementation (`apricot`), needed only for the Superfiltering.D diversity variant.
- **a sample scored by both the filter and the training model**, for the agreement check in Procedure step 4.
- **source labels**, if you want per-source rho and per-source IFD distributions rather than pool-wide ones.

## Outputs
- **a per-row score file** — `ppl_A_condition`, `ppl_A_direct`, their ratio, response token count, truncation flag — computed once and reusable at any budget and threshold at zero marginal cost.
- **the selected subset** at the requested ratio.
- **the IFD distribution, per source or pool-wide**, usable on its own as a dataset-quality read.

## Assumptions and prerequisites
- The IFD ranking is largely model-invariant. This is the claim the method rests on; the paper measures it rather than assuming it, and so should you.
- The filter model is used raw — no fine-tuning, no pre-experienced model, no held-out set.
- Rows reduce to a single `(Q, A)` pair; multi-turn conversations are outside the formula as written.
- Both passes must cover the same token span, which requires the filter's context window to reach past your rows' lengths.

## Procedure
1. **Score with the raw filter model**
   Action: Run the IFD two-pass computation (see the `...arxiv-2308-12032` card, Procedure steps 3–4) using the filter model untouched. Repo: `code_ifd/data_analysis.py`, `--model_name_or_path gpt2 --max_length 1024 --prompt none`.
   Why: No pre-experienced model, no warmup training and no held-out set means the scores never go stale when some upstream checkpoint changes.
   Note: Two forward passes per row, no backward pass — the whole cost model follows from that.
2. **Form the score**
   Action: The released code computes `ifd_ppl = ppl_A_condition / ppl_A_direct` (`code_ifd/put_analysis_to_data.py`), matching this paper's Eq. 2, `IFD(y|x) = PPL(y|x)/PPL(y)`.
   Why: That is `exp(s(A|Q) - s(A))`, which is **not** the same ranking as Cherry-LLM's loss ratio `s(A|Q)/s(A)`.
   Note: The two agree only at the `= 1` threshold. Record which one you used.
3. **Filter, then select**
   Action: Keep rows with `ifd_ppl < 1` (`code_ifd/select_data.py`, `--filter_threash 1`), sort descending, take the top k percent — "the top k-percent samples with the highest IFD scores under 1 are selected".
   Why: Scores at or above 1 are the pairs where the instruction does not help predict the response, i.e. misaligned rows.
   Note: The repo hardcodes `sample_num = int(52002 * sample_rate)`, the Alpaca size, rather than `len(json_data)`. Fix that before reuse or you silently get the wrong count.
4. **Verify transfer before trusting it**
   Action: Score a few thousand random rows with *both* the filter model and the model you will train. Compute Spearman rho and, separately, the overlap of the two top-k sets at your actual budget.
   Why: This is the step the paper's own tables demand — its rho values (0.679–0.893) were measured on single-generator English chat pools, and rho is not overlap.
   Note: If rho falls below ~0.6 overall, or on any source contributing a large share of the pool, score that source with the training model directly.
5. **(Optional) Superfiltering.D — add diversity**
   Action: Appendix A: select the top 20% by IFD first, then apply the Facility Location Function (`apricot`) over MiniLM embeddings to compress to 2%.
   Why: The stated hypothesis is that diversity metrics work better on a pre-filtered high-quality subset than on the raw mixed-quality pool.
   Note: This is the only route in either paper that reaches a budget as thin as 2%.

## Parameters to set
- **filter_model** — Role: computes the IFD ranking. How to set: as small as the transfer check allows. Default/range: GPT-2 124M is the headline; GPT-2-large, GPT-2-XL, GPT-NEO and LLaMA2-7B were all tested. Effect: every filter beat the full-data baseline, but the matched (student-sized) filter won by a clear margin — filter size buys ranking quality, and it is the only knob that does.
- **selection_ratio** — Role: budget. How to set: stay inside what was validated. Default/range: 5% (2,600), 10% (5,200), 15% (7,800); 2% (1,040) only with the diversity variant. Effect: below 5% neither the overlap evidence nor the downstream evidence covers you.
- **filter_threash** — Role: drops misaligned pairs before ranking. How to set: leave alone. Default/range: 1.0, strict `<`. Effect: raising it admits rows where the instruction does not condition the response at all.
- **max_length** — Role: token cap for both passes. Default/range: 1024. Effect: for GPT-2 this is the model's absolute context and cannot be raised; rows past it are scored on a prefix (see Failure modes).
- **prompt** — Role: template wrapped around the instruction. How to set: freeze it. Default/range: repo default `none`, a bare instruction plus newline; Cherry-LLM used the full Alpaca preamble. Effect: not ablated in either paper, so any change puts you off-protocol.

## Validation checks
- Reproduce the consistency measurement in miniature on your own data: Spearman rho between filter-model IFD and training-model IFD on a few thousand rows. Report per-source rho as well as global — the paper's 0.68–0.89 band was measured on English chat.
- Report top-k overlap at your actual budget, not just rho. The paper's own 5% overlaps run 0.24–0.52; a global rho of 0.8 with an overlap of 0.2 means the substitution is not safe where you are selecting.
- Confirm `ifd_ppl < 1` retains a usable population per source. If any source is >90% discarded, inspect before proceeding.
- Reproduce the negative control: rank by raw perplexity and confirm it produces a visibly different, worse-looking head than IFD. Perplexity selection measured 0.261 at 5% — if your IFD ranking correlates strongly with raw perplexity, the denominator is not working.
- Run a random subset of the same size as a control in the same batch, and run same-model IFD instead if the sweep fits — that is the configuration the paper measures as strictly better.

## Failure modes
- **Global rank consistency is not tail consistency.** Rho is computed over the whole ranking; selection only uses the head. With rho = 0.679 on Alpaca the top-5% overlap is 0.28, i.e. 72% of the picks differ, and thinner budgets sit in a region where nothing in the paper establishes agreement at all.
- **A small filter's context window is an architectural ceiling, not a setting.** GPT-2 stops at 1,024 positions. Worse, the two passes truncate differently: pass 1 (`Q+A`) loses the response tail while pass 2 (`A` alone) may not, so the ratio for those rows compares *different token spans* and is silently corrupt. Alpaca never hit this. Either exclude long rows from small-model scoring, or truncate `A` identically in both passes and flag the row.
- **Tokenizer mismatch.** IFD is per-token normalised, so two tokenizers average over different `N`. The paper's rho values already span a BPE/SentencePiece boundary on English, so the effect is survivable there — but byte-level BPE is far more expensive on non-Latin script. Do not assume it survives to multilingual rows; measure per-source.
- **The small filter is measurably worse than the matched one** (0.853 / 0.761 / 0.927 head-to-head). Superfiltering trades quality for time. If you have the time, do not make the trade.
- **Consistency is higher on cleaner pools.** §3.2: IFD rho exceeds perplexity rho on Alpaca-GPT4 and WizardLM-70K but not on Alpaca, "indicating an even higher consistency in IFD scores for these datasets". The mechanism is weakest on messy pools — and a heterogeneous multi-source mixture is messier than any of the three tested.
- **Diversity is out of scope by the authors' own admission.** Limitations (1): "Superfiltering primarily utilizes IFD scores to select data, focusing on instruction difficulty. Future enhancements should include additional dimensions such as data diversity." Across many sources an undiversified top-k can collapse onto one of them.

## Adaptation notes for instruction data selection
- **Check availability before designing around it.** If no sub-200M LM is present offline, the cost mechanism is unavailable as literally described. The nearest substitute is not another model: it is scoring a **uniform subsample with the training model itself**, at comparable wall-clock. That also lifts the effective selection ratio into the validated 5–15% band instead of far below it, which buys the cost benefit without the fidelity loss.
- **Take the free finding regardless.** §6.1 removes the pre-experienced-model stage from the IFD pipeline: a raw pretrained model suffices as scorer, with no fine-tuning and no held-out set. That saves a training run and removes a dependency that would invalidate the cached scores whenever it changed. Adopt it unconditionally.
- **When the filter and the student are the same model, you are in the paper's best configuration, not its advertised one.** Superfiltering is then a cost optimisation you mostly do not need, wrapped around a consistency result that reassures you the IFD ranking is not an artifact of one checkpoint.
- **Length interacts with the score, more sharply for a small filter.** IFD normalises both passes by the same `N`, so raw length does not scale it — but the instruction's information sits in the first response tokens, so as `N` grows `PPL(A|Q) → PPL(A)` and IFD drifts toward 1. Top-IFD therefore over-picks long responses. A tiny filter makes this worse both ways: its absolute perplexities are much higher (Figure 3 top), so its ratios compress toward 1 and the length drift dominates a larger share of the ranking; and its short context truncates precisely the long rows, scoring them on a prefix. Measure Spearman rho between IFD and response token count before selecting; if `|rho| > 0.3`, rank inside length deciles or within source.
- **Source composition will not survive naive top-k.** Length drift plus the absence of any diversity term points the selection at whichever large source has the longest responses; and any share of the pool that your benchmarks do not measure is invisible to IFD, which has no notion of the evaluation. Apply a source filter before scoring, and consider Superfiltering.D, the only configuration in either paper validated near a 2% budget.
- **Multi-turn rows are undefined** for a formula written for one `(Q, A)`. Use `Q` = everything before the final assistant message and `A` = the final assistant message, or exclude those rows from the sweep — but pick one rule and apply it uniformly.
- **Row budget is not token budget.** A length-drifting score changes the training token count of a fixed-row selection by a large factor, which changes the effective LR schedule and wall-clock, not just the data. Log the selected token count with every iteration.

## Implementation notes
- **Cost is two forward passes per row with the filter model and no backward pass**, so it is linear: FLOPs ≈ `2 · P · T`, with `P` the filter's parameter count and `T` the total token-forwards (about `|Q|+|A|` for pass 1 plus `|A|` for pass 2, per row).
- **Because cost is linear in `P`, only a filter much smaller than the training model buys anything.** A ~1.3B filter costs about what scoring with a 1B model costs; a sub-200M filter is what makes the mechanism worth running at all.
- **The realised speedup is well below the parameter ratio.** Tiny models under-utilise the GPU (small matmuls, launch-bound), so achieved MFU is low. The paper's headline ~20x is not a FLOPs ratio (7B/124M = 56x) but an implementation-bound wall-clock measurement; expect roughly the parameter ratio less MFU loss.
- **Paper's reported wall-clock on 52K rows** (hardware not stated): Superfiltering 8 min · ChatGPT scoring 120 min · same-model IFD with LLaMA2-7B 161 min · reward-model scoring 1,400 min. §5.2 notes the GPT-2 filter runs on a 6 GB consumer GPU and is "the only method that makes the filtering time shorter than the later training time".
- **What the pass buys** is a small per-row score record, written once and reusable at any budget and any threshold for every later iteration at zero marginal cost. Budget a little extra for the step-4 agreement check on a sample scored by both models — it is the only evidence that the substitution holds on your pool.

## Evidence from the paper
- The core result is a consistency measurement: Spearman rho between a weak filter's IFD ranking and LLaMA2-7B's runs **0.679–0.893** across three pools and four filter sizes, and rho rises monotonically with filter size (GPT-2 < GPT-2-large < GPT-2-XL < GPT-NEO < LLaMA2-7B).
- Global rho does not carry over to the selected sets. Top-5% overlap across those same cells is only **0.24–0.52**, so most of the picks differ even where rho is high. This is the paper's own number and its most important qualifier.
- A raw pretrained model suffices as the scorer: §6.1 states weak models act as proxies without fine-tuning on specific datasets, which removes the pre-experienced-model stage of the IFD pipeline at no cost.
- Downstream, GPT-2-filtered 5–15% subsets beat the full-data baseline on the Open LLM Leaderboard average and on GPT-4 pairwise winning scores for both LLaMA2-7B and 13B students; human evaluation of Alpaca 5% versus 100% at 7B came out 50 wins / 18 ties / 32 losses. MMLU is the consistent exception, moving down in several 7B cells and up at 13B.
- Same-model IFD beats the weak-filter substitute at every budget tested (0.853 / 0.761 / 0.927 head-to-head), and the paper says outright that it is the only method that outperforms Superfiltering. The trade being made is quality for time.
- The negative control is decisive: ranking by raw perplexity is catastrophically worse than random (0.261 at 5%, against random's 0.936), and only the IFD-based rows exceed a winning score of 1.0. Whatever IFD is measuring, it is not perplexity.
- The diversity variant (top 20% by IFD, then Facility Location over MiniLM embeddings) is the only configuration reaching a 2% budget, where it roughly held the full-data average while winning on pairwise score.

## Source paper
- **Title**: Superfiltering: Weak-to-Strong Data Filtering for Fast Instruction-Tuning
- **Year**: 2024 (v2, 07 Jun 2024)
- **Venue**: ACL 2024 main
- **Paper ID**: arxiv-2402.00530v2
- **URL**: https://arxiv.org/abs/2402.00530
- **Full text read**: https://arxiv.org/html/2402.00530v2
- **Code read**: https://github.com/tianyi-lab/Superfiltering (`code_ifd/data_analysis.py`, `code_ifd/put_analysis_to_data.py`, `code_ifd/select_data.py`)
- **Companion card**: `instruction-tuning-selection/from-quantity-to-quality-...-arxiv-2308-12032` (defines IFD; read it first)
