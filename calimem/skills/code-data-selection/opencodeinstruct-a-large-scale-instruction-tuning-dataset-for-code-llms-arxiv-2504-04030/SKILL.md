# OpenCodeInstruct: A Large-scale Instruction Tuning Dataset for Code LLMs

## One-line decision
Use this skill when the pool already carries per-row unit-test pass rates and LLM-judge scores and you must decide which of those columns to rank on; avoid it when rows carry no verification metadata and you cannot afford a 32B generation-and-judging pipeline to create it.

## Skill metadata
- **Skill type**: metadata-driven filtering of a pre-scored synthetic code pool
- **Paper kind**: dataset
- **Actionability**: high for the selection findings (they consume columns); low for the construction pipeline (four 32B passes plus sandboxed execution)
- **Evidence quality**: full_paper

## Goal
Build a 5M-sample Python code instruction dataset in which every row carries generated unit tests, execution feedback, and LLM-judge scores, then measure which of those signals actually picks better training rows at a fixed budget.

## Problem signature
- Modality: single-turn natural-language-to-Python instruction/response pairs.
- Data state: synthetic instructions grown from two seed populations; every row pre-scored by execution and by a judge.
- Scale regime: ~9M raw instructions, ~5M after cleaning; the selection ablation runs at 500k selected.
- Model requirement: none to consume the metadata. To reproduce it: a 32B-class instruct model and a sandbox.

## Use when
- Rows carry an execution pass rate, a judge score, or both, and you need to rank on one of them.
- You want the measured ordering of those two signals before you spend a training run finding it yourself.
- You need to interpret provenance fields such as seed origin or which generation operator produced a row.

## Do not use when
- Your pool has no verification metadata and no budget to generate it.
- Your target is multi-turn, agentic, or non-Python code — the dataset and every finding here are single-turn Python.
- You are choosing among several candidate solutions to one fixed problem. The filtering here discards whole question-solution pairs, which behaves differently.

## Required inputs
- **scored pool**: instruction/response rows carrying a unit-test pass rate and/or LLM-judge scores.
- **budget**: how many rows to select.

## Optional inputs
- **generation-operator field**: which evolutionary operation last touched the instruction (mutation ~ Evol-Instruct, crossover ~ Self-Instruct).
- **seed-origin field**: algorithmic (competitive-programming questions) versus generic (GitHub Python functions).
- **skill tags**: LLM-assigned data-structure and algorithm labels, three per row, drawn from a fixed list but not reliably inside it.
- **benchmark n-grams** for decontamination against your own evaluation.

## Outputs
- **selected subset** at the requested budget.
- **an ordering of the metadata columns** by how well ranking on each one trains a model.

## Assumptions and prerequisites
- The tests and the judge scores came from the same model family that wrote the solutions, so both inherit self-consistency bias.
- The pass rate is bimodal, with mass piled at 0.0 and 1.0; thresholding it is close to a binary split.
- The judge score is the mean of three 1-5 criteria, so the top of its range is a large usable stratum rather than a thin tail.

## Procedure
1. **Seed from two distinct populations**
   Action: Combine a large generic seed set with a smaller high-quality algorithmic one — 1.43M instructions produced by running OSS-Instruct over GitHub Python functions, plus 25,443 competitive-programming questions from TACO.
   Why: Seed size and domain coverage moved downstream code performance more than any later filter did.
   Note: Only the OSS-Instruct *instructions* were kept; its solutions were discarded and regenerated later by a stronger coder model.
2. **Grow instructions with two operators**
   Action: Run Genetic-Instruct for one generation. Mutation rewrites a single instruction under one of five Evol-Instruct tasks; crossover prompts for several new instructions from a set of seeds. This yielded ~9M instructions.
   Why: The operators cover different ground — crossover widens the domain, mutation varies difficulty around an existing problem.
   Note: The operator that last touched a row is recorded. Models trained on each partition separately were competitive with each other.
3. **Clean and decontaminate**
   Action: Drop instructions that embed Python code snippets; remove n-gram overlap with the evaluation benchmarks. ~5M rows survive.
   Why: Code-carrying instructions came mostly from the repair/refactor Evol task and were noisy for text-to-code training; leakage inflates scores without improving the model.
   Note: Their n-gram list targeted the benchmarks they reported. Redo this against whatever you evaluate on.
4. **Generate responses with the strongest coder you have**
   Action: Prompt a code-specialised instruct model for the solution to each instruction.
   Why: The student inherits the teacher's benchmark profile; swapping the response model changed downstream scores by several points.
   Note: They capped generation at 1024 tokens, which truncated a reasoning-heavy teacher and cost it quality. Check the length cap before blaming the teacher.
5. **Generate and execute unit tests**
   Action: Prompt for 10 assertion-style tests per (question, solution) pair, execute the solution against them, store the per-test results and the pass rate.
   Why: Produces an execution-grounded correctness column that is free to read afterwards.
   Note: The prompt bans pytest/unittest imports and requires each assert to stand alone and run immediately. The resulting distribution is bimodal: mass at 1.0 from self-consistency bias, mass at 0.0 from wrong tests, timeouts, and non-executable solutions.
6. **Score with an LLM judge**
   Action: Apply a 1-5 rubric over three criteria — requirement conformance, logical correctness, edge-case consideration — returning JSON scores with justifications; store the three and their average.
   Why: The judge assesses whether the response answers the instruction, not merely whether it runs.
   Note: It skews high for the same reason the tests do. The usable signal is at the top bin, not in the middle of the scale.
7. **Select on the metadata**
   Action: At a fixed budget, filter on the judge score first; fall back to the pass rate only when no judge score exists.
   Why: That is the ordering the paper measured, and the gap between the two is larger than the gap between the pass rate and random.
   Note: Filtering on execution alone discards unique questions whose solutions are correct but awkward to run, and that diversity cost mostly cancels the correctness gain.

## Parameters to set
- **tests_per_row** — Role: How many assertions are generated per pair. How to set: Enough to separate solutions without letting one bad assertion dominate. Default/range: 10 in the paper. Effect: More tests raise the chance a single faulty assertion zeroes an otherwise good row.
- **judge_threshold** — Role: Cut on the averaged 1-5 judge score. How to set: Take the top bin. Default/range: average exactly 5.0 is the filter that was validated. Effect: Lower cuts admit many more rows and dilute fast, because the distribution is compressed at the top.
- **pass_rate_threshold** — Role: Cut on the fraction of generated tests passed. How to set: Treat as binary, all-pass versus not. Default/range: 1.0. Effect: Intermediate thresholds select very few rows given the bimodal shape.
- **budget** — Role: Rows kept. How to set: The filters were validated in a keep-a-lot regime. Default/range: 500k of 5M, i.e. 10%. Effect: The paper's data-scaling curve kept improving to the full 5M, so these filters are untested at aggressive pruning ratios.
- **seed_mixture** — Role: Ratio of algorithmic to generic lineage. How to set: the paper used both in full and did not sweep this ratio. Default/range: not tuned; both were used in full. Effect: Models trained on either lineage alone were close on function-level benchmarks, and the combination beat both.

## Validation checks
- Confirm your two columns agree in direction before trusting either: in the paper the judge-selected subset had a higher mean execution pass rate (77.4%) than a random subset (72.4%).
- Plot the pass-rate histogram. If it is not bimodal, your pool's tests were generated differently and the thresholds here do not transfer.
- Always run a random subset of the same size as a control. The execution filter beat random by well under a point, which is inside the noise of many setups.
- Re-run n-gram decontamination against your own evaluation set, not the dataset's.

## Failure modes
- The tests, the judge, and the solution all come from the same model family, so a confidently wrong solution is confidently graded correct and survives every filter.
- All-tests-pass filtering removes distinct questions with acceptable solutions — timeouts, I/O-shaped problems, wrong generated assertions — trading diversity for correctness.
- A zero pass rate means "did not execute", not "wrong". Training on the failures is clearly worse than random; excluding them is only marginally better than random.
- Both score columns have almost no dynamic range in the middle, so ranking by them mostly reproduces a top-bin-versus-rest split.
- Instruction phrasing matters independently of any score: the same content restated as a code-to-code function-signature prompt trained a measurably worse model than the natural-language form.

## Adaptation notes for code data selection
- Both scores are pre-computed columns: expensive to produce, free to consume. The pass rate is typically stored as a per-row averaged test score.
- If the three judge sub-scores are retained, they are not interchangeable — requirement conformance and edge-case handling carry information that logical correctness does not.
- Seed origin and generation operator are recorded per row. The paper built the dataset with both operators and reports that each contributed distinct value and that models trained on either partition alone were competitive; it did not test selecting a subset of the pool by either field. Because the field is a precomputed column, shifting the selected subset's composition along it is one of the cheapest levers to probe, and stepping the share (rather than jumping straight to an extreme) maps how the score responds. The paper's "competitive" result was measured at 500k rows on a 7B base, so it does not settle what happens at a much smaller budget or a smaller base model.
- In the paper, natural-language instruction phrasing beat code-to-code phrasing.
- Read the headline benchmarks separately, not only their mean: a composition change can move function-completion pass rates while leaving another benchmark flat, and the mean hides both the gain and where it came from.
- Rows whose instruction embeds a code snippet were deliberately dropped upstream; if you see them, they are outside the intended distribution.

## Implementation notes
- Construction cost: one 32B pass for instructions, one for responses, one for 10 tests per row, one for judging, plus sandboxed execution of every solution. Selection cost afterwards is a column read and a sort.
- Genetic-Instruct is iterative but was run for a single generation; further generations were not needed at this scale.
- Deduplication is n-gram based and happens inside the generation framework, before any scoring, so the scores are not what removes duplicates.

## Evidence from the paper
- In one controlled comparison at 500k rows selected from 5M, fine-tuning the same 7B base, the ordering was: judge-score top bin > all-tests-pass > random > all-tests-fail.
- The gaps are asymmetric and that asymmetry is the finding. Selecting rows that passed every generated test beat random by only a few tenths of a point on function-level pass@1. Selecting rows that failed every test lost ground against random on every benchmark reported, by up to about three points. Selecting the judge's top bin gained roughly one to three points over random.
- The paper's explanation: it filters whole question-solution pairs rather than picking the best solution to a fixed problem, so execution filtering pays a diversity cost. The judge is agnostic to whether the code is directly executable, so it does not pay that cost.
- The two signals correlate — the judge-selected subset had a higher mean execution pass rate than the random one — but they are not redundant, and the judge is the better selector.
- Both distributions skew high because the same model wrote and assessed the solutions, a self-consistency bias the authors name explicitly.
- Off the selection axis: larger and more varied seed sets helped; both generation operators contributed distinct value; natural-language instruction phrasing beat code-to-code phrasing; and adding data kept helping all the way to 5M rows.

## Source paper
- **Title**: OpenCodeInstruct: A Large-scale Instruction Tuning Dataset for Code LLMs
- **Year**: 2025
- **Venue**: arXiv preprint (marked "Work in progress")
- **Paper ID**: arxiv-2504.04030
- **URL**: https://arxiv.org/abs/2504.04030
- **arXiv ID**: 2504.04030v2
