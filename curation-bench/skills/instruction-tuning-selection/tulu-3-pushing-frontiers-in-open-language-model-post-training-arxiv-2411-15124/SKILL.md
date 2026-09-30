# Tulu 3: Pushing Frontiers in Open Language Model Post-Training

## One-line decision
Read this before choosing a source mixture: it is a leave-one-group-out ablation over a specific 939,344-row, 19-source instruction mixture, and it says which source group is load-bearing for which benchmark. Do not read it as a selection algorithm — it contains none, and every number in it was measured at 8B or 70B on the full mixture, never on a subset of it.

## Skill metadata
- **Skill type**: mixture — leave-one-group-out ablation over provenance categories, plus an n-gram decontamination rule
- **Paper kind**: empirical-study
- **Actionability**: high wherever the pool shares this mixture's provenance taxonomy; the results rank *groups*, never examples, so they set proportions and nothing finer
- **Evidence quality**: full_paper

## Goal
Set per-source-group proportions using the paper's measured cost of deleting each group, and remove eval-overlapping rows with the paper's own 8-gram decontamination rule. Both are computable from `{messages, id, source}` alone.

## Problem signature
- Modality: text instruction rows tagged with a provenance `source` string.
- Data state: the paper's artifact *is* the mixture. Its "# Prompts used in SFT" column sums to **939,344 rows across 19 sources**, grouped into seven categories.
- Scale regime: the paper trains on 100% of those rows and performs no subset selection anywhere. Its smallest data point is a 5% stratified subsample used only for a data-scaling figure.
- Model requirement: none for the mixture decision, none for decontamination.
- Paper's regime: Llama 3.1 8B and 70B, full-parameter SFT — lr 5e-6, effective batch 128, 2 epochs, 4,096 max tokens, 32 GPUs × ~6 h at 8B — plus Qwen 2.5 7B and Qwen 2.5 Math 7B in a base-model ablation. **Nothing at or near 1B is trained on this mixture anywhere**; small Llama 3.2 models appear only as external instruct models in comparison tables. Evaluated with MMLU 0-shot CoT, BBH 3-shot CoT, GSM8K 8-shot CoT, MATH 4-shot CoT flex, IFEval prompt-loose, TruthfulQA 6-shot, plus HumanEval, AlpacaEval-2 and a safety average.

## Use when
- You are deciding how much budget each source group gets and want a prior measured on this mixture rather than transferred from a different one.
- You need to know which part of this mixture no reasoning or knowledge benchmark rewards.
- You want to know why IFEval is the benchmark most exposed to a mixture choice.

## Do not use when
- You want a per-example score. This paper ranks groups, never examples.
- You want to predict the *magnitude* of a change at a different model scale. The deltas are 8B full-parameter fine-tunes; treat their signs as informative and their sizes as not.
- Your pool does not share this provenance taxonomy. The group results are attached to named datasets, not to abstract categories, so a category label alone does not carry them.

## Required inputs
- **pool**: rows with a `source` field. Nothing else is needed for the mixture work.
- **eval prompts**: the prompt text of the target benchmarks, for the decontamination index. Test *answers* are never needed and never touched.

## Optional inputs
- **benchmark train/dev splits**, which turn the same 8-gram index into a free source-relevance ranking.
- **per-row token counts**, so that a mixture change does not silently become a token-budget change.
- **the released decontaminated versions of the sources**, if you want to know what has already been removed before re-running the rule.

## Outputs
- **per-group proportions** for the budget, each carrying the measured cost of deleting that group.
- **a contamination report**: which rows, and which whole sources, exceed the coverage thresholds.
- **optionally, a source-versus-benchmark proximity ranking**, from the same index pointed at train/dev splits instead of test.

## Assumptions and prerequisites
- The pool's `source` strings map onto the paper's categories. If they have been remapped, every group-level result is void.
- Group ablations are read as group ablations: one removal deletes several datasets across several skills at once, so per-dataset attribution is the reader's inference, not the paper's.
- The harness matters. All numbers use the paper's evaluation settings, so only *deltas* transfer to a different harness — never baselines.

## Procedure
1. **Map the pool's sources onto the paper's seven categories**
   Action: Use the SFT-column counts, with each category's share of 939,344.
   Why: Every ablation result below is stated at this granularity, so the mapping is the precondition for using any of them.
   Note: If recomputed shares do not land within about a point of these, the source strings have been renamed or remapped and the ablation cannot be applied.
   - General 116,872 (12.4%) — hardcoded 240, oasst 7,132, no_robots 9,500, wildchat 100,000
   - Knowledge 104,982 (11.2%) — flan_v2 89,982, sciriff 10,000, tablegpt 5,000
   - Math 334,252 (35.6%) — persona MATH 149,960, persona GSM 49,980, persona algebra 20,000, openmathinstruct-2 50,000, numinamath-tir 64,312
   - Coding 142,275 (15.1%) — persona python 34,999, evol_codealpaca 107,276
   - Safety 110,983 (11.8%) — coconot 10,983, wildjailbreak 50,000, wildguardmix 50,000
   - Multilingual 100,000 (10.6%) — aya
   - Precise IF 29,980 (3.2%) — persona IF
2. **Price the safety and multilingual blocks first**
   Action: Removing Safety at 8B moved MMLU −0.1, BBH +0.4, GSM8K +0.7, MATH +1.1, IFEval −1.8 and the safety average −18.4. The multilingual block (aya, 100,000 rows) is never ablated at all.
   Why: The paper's own conclusion is that safety data is "generally orthogonal" to the capability evaluations, so where no safety or multilingual benchmark is scored, this is the cheapest large cut available.
   Note: Together the two categories are 210,983 rows — **22.5% of the mixture** freed before any scoring happens, at zero compute.
3. **Give Precise IF a floor far above its share**
   Action: Removing all Persona data at 8B cost IFEval 72.8 → **53.6 (−19.2)**, the largest single-benchmark move in the paper's SFT section.
   Why: Precise IF is only 3.2% of the mixture, so a proportional draw contains very few such rows while the benchmark they drive is the most mixture-sensitive one measured.
   Note: 29,980 rows are available, so a floor of a few thousand can be raised without any repetition.
4. **Do not assume the persona math rows are what carry GSM8K and MATH**
   Action: Removing *all* Persona data — 219,940 math rows among them — moved GSM8K **+0.6** and MATH only −1.4, while removing the Math category moved GSM8K **−12.1** and MATH **−8.0**.
   Why: Read together, that points at numinamath-tir and openmathinstruct-2 as the actual math carriers and at the persona-math rows (23.4% of the mixture) as close to inert at 8B.
   Note: This is an inference from the ablation table. The paper never decomposes its math ablation, so verify it with one arm before acting on it.
5. **Decontaminate with the paper's rule, if at all**
   Action: Compute 8-grams of the **prompt / user turns only**, never the completions. Build an inverted index from 8-gram → eval-item ids, stream the pool prompts, and mark the matched token positions of each eval item a row hits. A row is contaminated with respect to an eval item when **>50% of that item's tokens** are covered by 8-grams shared with that one row; a whole source is contaminated when its rows hit **>2% of the items** in any one benchmark.
   Why: An n-gram rule at this granularity rejects distributional coincidences that an embedding-similarity rule would flag, which is why the authors chose it.
   Note: Drop a flagged source entirely if the drop does not cost accuracy; otherwise drop only the matching rows. See Failure modes — running this lowered the paper's own scores.
6. **Reuse the index as a free relevance score**
   Action: Point the same machinery at benchmark *train/dev* splits to rank sources by distributional proximity to each target task.
   Why: The index is already built, so the ranking costs one extra pass and no model.
   Note: Pointing it at test splits is contamination, not selection. Keep the two runs separate and label them.

## Parameters to set
- **n_gram** — Role: contamination granularity. How to set: follow the paper, which follows Llama-3. Default/range: 8. Effect: smaller n floods the index with distributional coincidences, which is exactly why embedding-based matching was rejected.
- **token_coverage_threshold** — Role: when one eval item counts as matched by one row. How to set: leave at the paper's value unless you are deliberately widening the net. Default/range: 0.50. Effect: lowering it makes near-paraphrases count as contamination.
- **source_overlap_threshold** — Role: when a whole source counts as dirty. Default/range: 0.02 of a benchmark's items. Effect: a source-level kill switch; at 2% it fired on five of the mixture's sources.
- **precise_if_floor** — Role: minimum instruction-following rows in the selection. How to set: no paper value exists. Default/range: the 19.2-point IFEval result argues for well above the proportional 3.2% share; a few thousand rows are available to draw on. Effect: this is the single most leveraged proportion in the mixture.

## Validation checks
- Recompute group shares from `source` on the actual pool and confirm they reproduce the paper's category percentages within a point. If they do not, every group-level result is void.
- After dropping the safety and multilingual blocks, confirm the remaining candidate pool is about 728,000 rows before selecting from it.
- Confirm where each target benchmark actually sits for the model being trained. A benchmark at chance makes the corresponding ablation arm unfalsifiable, and its budget is better reallocated.
- The Precise-IF arm is the highest-expected-value single test here: proportional share versus a raised floor, everything else held. The predicted move is on IFEval and nothing else.

## Failure modes
- **Decontamination costs score.** The paper states plainly that two intermediate mixtures "were the result of running multiple rounds of decontamination, causing small drops in performance", and the released mixture already ships decontaminated versions of five sources. Re-running the same rule on it can only subtract. Run it to *measure* residual leakage, not to raise a number.
- **Reading a group ablation as a source ablation.** "w/o Persona" deletes five datasets across three skills at once. Any attribution to one of them is the reader's, not the paper's.
- **Token budget drift.** These are row counts. The persona math rows are the longest in the mixture, so rebalancing rows toward or away from math changes training tokens several-fold — and with them the schedule and the wall clock. That confound looks exactly like a mixture effect.
- **Copying the paper's proportions.** They are optimal for *keeping everything*. Under a tight selection budget the binding constraint is the opposite question — what to cut — and the ablation answers that one, not the proportions table.

## Adaptation notes for instruction data selection
- The safety-plus-multilingual block is 22.5% of this mixture and the largest uncontroversial cut whenever the evaluation contains no safety or multilingual benchmark. It costs nothing to make and needs no scoring pass.
- Math is 35.6% of the mixture and roughly two-thirds of that is persona-math the ablation suggests is near-inert. Where a math benchmark sits at or near floor for the model being trained, that block is where budget is most likely being wasted.
- Precise IF is 3.2% of the mixture and owns a 19.2-point swing on one benchmark — by a wide margin the most leveraged group per row, and the one a proportional draw underweights hardest.
- Multi-turn structure exists only in wildchat and oasst1 (about 40% of their rows). Deleting WildChat cost 2.7 IFEval and 4.9 AlpacaEval at 8B, so the chat-format contribution is the part most likely to fail first at smaller model scale.
- Every number here uses the paper's harness — 0-shot CoT MMLU, prompt-loose IFEval, 6-shot TruthfulQA. Under a different harness only the *deltas* are comparable, never the baselines.

## Implementation notes
- **The mixture decision costs nothing**: reading a `source` column and doing arithmetic, with zero forward passes.
- **Decontamination is CPU-only and linear in the pool.** Tokenize prompts, hash 8-grams, probe an inverted index built on the *eval* side — index the small side so memory is bounded by the eval set rather than the pool, and shard the pool pass across cores. At this mixture's size that is roughly 20–60 minutes of single-threaded Python, no GPU.
- **The relevance-scoring reuse is free once decontamination is paid**: same pass, same index, different target splits.
- **Training compute the paper reports**: Llama 3.1 8B full-parameter SFT at lr 5e-6, effective batch 128, 2 epochs, 4,096 max tokens, 32 GPUs for about 6 hours. Every ablation row is one such run, which is why the ablation is group-level rather than per-source.

## Evidence from the paper
- The central result is a leave-one-group-out ablation at 8B on the full mixture. Deleting the Math category cost GSM8K **12.1** points and MATH **8.0**. Deleting all Persona data cost IFEval **19.2** points — the largest single-benchmark move in the SFT section — while leaving GSM8K slightly *up*.
- Removing Safety moved every capability benchmark by at most 1.8 points in either direction while the safety average fell 93.1 → 74.7. The paper reads safety data as "generally orthogonal" to the capability evaluations.
- Removing WildChat was mildly negative almost everywhere and cost AlpacaEval-2 12.4 → 7.5; removing Persona also cost HumanEval 86.2 → 84.5 and HumanEval+ 81.4 → 79.0.
- The IFEval result is partly overfitting, and the paper says so. On the *unseen* evaluation suite, removing Persona moved IFEval-OOD 17.6 → **18.0, up**, while the development IFEval fell 19.2 — the authors' own reading being that their "choices overfit to the development evaluations in Precise Instruction Following".
- TruthfulQA anti-scales with mixture size. Stratified subsamples at 5/10/25/50/75/100% show the average and GSM8K rising with data while "TruthfulQA performance actually drops as the amount of data in the mix increases". Those values live in a figure that is not transcribed in the HTML, but the direction is corroborated by the ablation table, where the two removals that shrink the mixture most are also the two that raise TruthfulQA.
- Decontamination has already been applied to five of the mixture's sources before release — evol_codealpaca, wildchat-gpt4, wildjailbreak, wildguardmix and numinamath-tir each lost between 0.7% and 11.3% of their rows — and the authors record that those rounds caused small performance drops.
- The paper performs no subset selection at any point. Its smallest data point is the 5% stratified subsample in the scaling figure, whose values are not numerically readable.

## Source paper
- **Title**: Tulu 3: Pushing Frontiers in Open Language Model Post-Training
- **Year**: 2024 (v1 22 Nov 2024; v5 14 Apr 2025)
- **Venue**: arXiv preprint (Allen Institute for AI)
- **Paper ID**: arxiv-2411.15124
- **URL**: https://arxiv.org/abs/2411.15124
- **Full text read**: https://arxiv.org/html/2411.15124v5 — Tables 7, 8, 10, 11, 12, 32; Sections 3.2, 4.1, 4.2, 4.3, 7.4.1
