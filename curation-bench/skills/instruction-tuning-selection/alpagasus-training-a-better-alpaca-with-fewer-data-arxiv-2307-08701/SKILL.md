# AlpaGasus: Training A Better Alpaca with Fewer Data

## One-line decision
Use this when a strong external LLM judge is reachable and the defect you expect is response incorrectness; skip it otherwise, because the mechanism is one API call per row with no local fallback, and the paper's own closed-form results show MMLU regressing while all the large margins come from a GPT-4 judge.

## Skill metadata
- **Skill type**: external-judge quality filtering — per-row score, hard threshold, nothing learned from the pool
- **Paper kind**: operational-method
- **Actionability**: high where a graded API judge is available; zero where it is not, since the paper describes no substitute
- **Evidence quality**: full_paper

## Goal
Discard instruction-tuning examples whose *response* is wrong or irrelevant, by having a strong API LLM score each (instruction, input, response) triplet on a single named dimension and keeping only triplets above a threshold. Target: a model trained on the surviving 17.75% that beats the model trained on all of it.

## Problem signature
- Modality: single-turn (instruction, input, response) triplets. Not multi-turn.
- Data state: pool is machine-distilled and known-dirty. Alpaca-52k's responses came from Text-Davinci-003; the paper's premise is that many are "incorrect or irrelevant".
- Scale regime: LLaMA-1 7B and 13B for the main results, LLaMA-2 in Appendix A.3 — nothing below 7B. Pools Dolly-15k, Alpaca-52k, GPT4LLM-52k. Budget/pool ratios 17.75% (Alpaca), 20% (Dolly), ~25% (GPT4LLM). Pool size is never varied; only the budget within a fixed pool.
- Evaluation: GPT-4 pairwise judging on Koala (180), Vicuna (80), WizardLM (218) and Self-Instruct (252) prompts for the headline results, plus MMLU 5-shot, BBH 3-shot, DROP 3-shot and HumanEval 0-shot through the InstructEval harness.
- Model requirement: a graded external judge (ChatGPT or Claude-2). No local scorer is trained; nothing is learned from the pool.

## Use when
- You have access to a graded LLM judge and the pool is small enough that one API call per row is affordable.
- The defect you expect is *response incorrectness*, not redundancy, not imbalance, not length.
- Your target metric is free-form chat quality judged pairwise, which is what all the paper's headline results measure.

## Do not use when
- No judge is reachable. Procedure step 2 is the entire method and the paper offers no local fallback and no released artifact to consume instead.
- Your evaluation is closed-form benchmarks. Table 2 shows MMLU *regressing* under this filter at both model sizes.
- Your pool is already response-curated, or is code/math heavy — the filter deleted 88.16% of coding-related rows against an 82.25% average, and the authors attribute the model's weakened coding skill to exactly that.

## Required inputs
- **pool**: (instruction, input, response) triplets.
- **judge**: a graded API LLM — ChatGPT for the main results, Claude-2 in Appendix A.2.
- **rating prompt** `p_G`: one templated prompt with a `dimension` slot.
- **threshold** `τ`: a scalar on the 0-5 scale.

## Optional inputs
- **per-source or per-category labels**, to compute keep rates after filtering — the diagnostic that caught the coding collapse.
- **a second judge**, to check the filter is not a property of one model family; the authors rerun the whole pipeline with Claude-2.
- **smaller random draws from the kept set**, if you want the budget curve inside the filter (3k and 6k were drawn at random from the 9k).

## Outputs
- **a per-row score** on the named dimension — 0.5 granularity from ChatGPT, 1.0 from Claude-2 — with an explanation alongside each score.
- **the kept subset** `S = {x : G(x, p_G) ≥ τ}`, whose size is an output of the threshold, not an input.
- **per-category keep rates**, which are what reveal mixture drift.

## Assumptions and prerequisites
- One scalar dimension captures the defect. Main runs use `"accuracy"`; Appendix A.5 repeats everything with `"helpfulness"`.
- Rows are comparable to each other on that scale — a single accuracy score only means the same thing across rows of broadly similar shape and length.
- The training recipe is held fixed so the comparison is about the data; epochs were raised only for the smaller Dolly subsets, to avoid under-training.

## Procedure
1. **Pick the rating dimension**
   Action: instantiate the `dimension` slot in `p_G`. Main experiments use `"accuracy"`; Appendix A.5 repeats the whole pipeline with `"helpfulness"`.
   Why: the dimension, not the threshold, decides how much survives — `helpfulness` needed only 2k rows to beat the full set against 9k for `accuracy`.
   Note: the full prompt is a rendered figure with no alt text, so the exact wording is not recoverable. What is stated: it takes the triplet, asks for a score on a **0 to 5** scale on the named dimension, and asks for an explanation alongside the score.
2. **Score every row once**
   Action: one judge call per row over the whole pool.
   Why: this is the entire mechanism; nothing is learned from the pool itself.
   Note: ChatGPT returns scores at 0.5 granularity and Claude-2 at 1.0; the authors flag the coarser scale as a limitation of a 5-point rubric.
3. **Read the score histogram and pick τ**
   Action: `τ = 4.5`, chosen "according to the score histogram", and reused unchanged for Dolly and GPT4LLM.
   Why: the score distribution, not a validation model, is what sets the cut.
   Note: it was never tuned against a validation model, and loosening it converges back to the full-data model.
4. **Keep `S = {x : G(x, p_G) ≥ τ}`**
   Action: Alpaca 52,002 → **9,229** (17.75% kept, 82.25% discarded); Dolly 15,000 → **2,996**; GPT4LLM ~52,000 → **13,721** (~25%).
   Why: this is a hard threshold, not a ranked budget — the surviving count falls out of τ.
   Note: compute per-category keep rates here. The coding collapse was only visible at this step.
5. **Fine-tune with the unchanged base recipe**
   Action: same script and hyperparameters as the full-data baseline. 7B: 3 epochs, lr 2e-5, batch 128, 4x A100-80GB. 13B: 5 epochs, lr 1e-5, batch 128, 8x A100-80GB.
   Why: holding the recipe fixed is what makes the comparison a data comparison.
   Note: for the much smaller Dolly subsets the authors raised epochs to 10 and 15 to avoid under-training.
6. **Evaluate against both baselines**
   Action: GPT-4 pairwise judging over the four test sets, both response orders, Win defined as two wins or one win plus one tie, reported as `(#Win − #Lose)/#Testset + 1`; plus the closed-form harness.
   Why: the margin over full data and the margin over an equal-size random draw are different sizes and point in different directions.
   Note: run both orders — the paper flags judge position bias explicitly.

## Parameters to set
- **dimension** — Role: the single axis the judge scores. How to set: name the defect you expect. Default/range: `"accuracy"` in the main results, `"helpfulness"` in A.5. Effect: it changes the surviving set size by ~4.5x, and with it the budget at which the method wins.
- **τ** — Role: keep-threshold on the 0-5 scale. How to set: read it off the score histogram. Default/range: **4.5**; 4.0 was also tested and kept 39k rows. Effect: a cliff, not a knob — the 39k model beat the full-data model on two of four test sets and lost to the 9k model, so loosening gives up the gain without recovering coverage.
- **budget within the kept set** — Role: how many of the survivors to train on. How to set: use all of them unless you are probing the curve. Default/range: 9k of 9,229; 3k and 6k tested. Effect: 9k was best on all four test sets and ~6k was the minimum to match full data, so more high-quality data kept helping — the ceiling was the filter, not the budget.
- **judge model** — Role: who produces the score. How to set: any graded LLM judge. Default/range: ChatGPT (9k kept) or Claude-2 (8k kept). Effect: the Claude-2 subset beat the full-data model on 3 of 4 test sets, so the result is not unique to one judge, but the scale granularity changes.

## Validation checks
- Compare against a **random subset of identical size**, not only against full data. That comparison is where the method's real margin lives, and it is much smaller than the full-data comparison suggests.
- Plot the score histogram before choosing τ. The published threshold was read off a histogram, not tuned.
- Check per-source keep rates after filtering. The coding collapse was only found by looking at per-category ratios afterwards.
- Run both response orders in any pairwise judging, and define Win as two wins or one win plus one tie; the paper flags position bias explicitly.

## Failure modes
- **Category collapse.** A per-example quality score with no balance constraint silently rewrites the mixture. Coding rows were cut at 88.16% and the resulting model was worse on coding skills — the authors state this as the cause.
- **Closed-form regression.** MMLU dropped at both 7B and 13B. Free-form chat quality and knowledge benchmarks moved in opposite directions.
- **Threshold is a cliff, not a knob.** The middle of the range gave up the gain without recovering the coverage.
- **Coarse judge scale.** Claude-2 emitted only integer scores; the authors say a 5-point scale "does not suffice" for fine-grained separation.
- **Judge and evaluator are the same family.** ChatGPT filters the data and GPT-4 judges the result. A human study and an alternative judge prompt are offered against circularity, but the free-form margin is never established independently of an OpenAI model.

## Adaptation notes for instruction data selection
- **The judge is the method.** There is no released artifact to download instead and no local fallback in the paper, so availability decides whether this axis is open at all.
- **A single accuracy score is not comparable across heterogeneous sources.** Alpaca-52k is uniformly one teacher's output, so "the response is wrong" is a coherent, common defect. A mixture built from many generators with very different response shapes and lengths does not share one scale.
- **Length is a confound this pool did not have.** On a mixture with a wide per-source length spread, any per-example score correlated with length becomes a source selector.
- **Data that no benchmark measures is invisible to an accuracy filter.** Safety, refusal and multilingual rows are scored on the same axis as everything else, so the filter has no opinion about whether they can help the metric.
- **Structural correlates of the defect the judge catches are cheap and are not the same thing.** Empty or near-empty responses, responses shorter than the instruction, responses that restate the instruction, missing terminal punctuation, template or placeholder strings, exact and near-duplicate responses — all computable without a model. They catch formatting pathology, not factual error, and the overlap between the two populations is unmeasured.
- **A local likelihood score is a different axis, not a proxy.** Mean per-token NLL of the response, or an IFD-style conditioned/unconditioned loss ratio, is model-scoring: a base model has no calibrated notion of factual accuracy, and the direction is ambiguous (low NLL can mean fluent-and-generic, high NLL can mean wrong *or* informative). None of this paper's numbers may be attached to it.
- **The one finding that transfers for free**: whatever selector is used, compute per-source keep rates afterwards and compare them to the pool's baseline shares. The paper's sharpest lesson is that it did not do this and lost coding as a result.

## Implementation notes
- Cost scales as **one judge API call per row over the whole pool**, paid before any training happens. There is no cheaper variant in the paper and no way to score a fraction of the pool and generalise.
- The input side of that pass is the full triplet plus the rating prompt's overhead, so token cost tracks the pool's mean row length, not row count alone.
- The paper reports *training* cost only, and it falls with the subset: 7B 80 min → 14 min ($27.31 → $4.78); 13B 5.5 h → 1 h ($225.28 → $40.96). **The cost of the rating calls is never reported.**
- Substituting a local model as the judge is one forward pass per row and therefore cheap, but it is a different method with no support in this paper — a 0-5 score from a small rater is an uncontrolled new variable.

## Evidence from the paper
- The headline claim is validated at a **17.75% keep rate**: a model trained on 9,229 judge-filtered Alpaca rows beat the model trained on all 52,002 in GPT-4 pairwise judging on all four test sets.
- **The two baselines give opposite readings.** Against a random subset of the same size the filter wins on every closed-form benchmark, but by 0.15-1.87 points. Against full data the closed-form gains are ≤0.75 points and MMLU regresses at both model sizes (−2.08 at 7B, −1.77 at 13B).
- The large margins all live in the GPT-4-judged free-form comparisons, which are reported only as bar charts — **no numeric win/tie/lose counts appear in the text**, so no free-form delta is quotable.
- A human study on 160 prompts with 3 annotators and majority vote gave **63 win / 64 tie / 33 lose** for the filtered 13B model against the full-data one.
- **More high-quality data kept helping**: 3k < 6k < 9k on all four test sets, with ~6k the minimum to match full data. There is no evidence in this paper about much tighter keep rates.
- **The rating dimension matters more than the threshold**: `"helpfulness"` needed only 2k rows to beat the full set against 9k for `"accuracy"`.
- **The filter rewrote the mixture**: 82.25% of rows discarded overall against 88.16% of coding-related rows (718 → 85), which the authors name as the cause of weakened coding skill. The result replicates with a second judge — a Claude-2-filtered 8k subset beat full data on 3 of 4 test sets.

## Source paper
- **Title**: AlpaGasus: Training A Better Alpaca with Fewer Data
- **Year**: 2023 (v1 2023-07-17); v5 2024-02-13
- **Venue**: not stated on the arXiv abs page (comments field lists "32 Pages; 29 Figures; 15 Tables")
- **Paper ID**: arxiv-2307.08701v5
- **URL**: https://arxiv.org/abs/2307.08701
- **Full text read**: https://arxiv.org/html/2307.08701v5
- **Project page**: https://lichang-chen.github.io/AlpaGasus/
- **Not recoverable from the HTML**: Figure 3 (the rating prompt) and the free-form win/tie/lose bar charts (Figs. 5-9) are rendered images with no alt text.
