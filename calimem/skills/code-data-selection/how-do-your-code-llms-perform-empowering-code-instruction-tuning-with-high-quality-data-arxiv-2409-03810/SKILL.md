# How Do Your Code LLMs Perform? Empowering Code Instruction Tuning with High-Quality Data

## One-line decision
Use this skill when you must rank a heterogeneous code instruction pool on three axes at once — instruction complexity, execution-verified response quality, and embedding diversity — and when you first need to know whether the pool leaks your benchmark; avoid it when you cannot execute generated code or host the scorer models it depends on.

## Skill metadata
- **Skill type**: multi-signal scoring plus greedy diversity-gated sampling
- **Paper kind**: operational-method
- **Actionability**: medium — the leakage check and the diversity gate are cheap; the quality dimension needs a 70B test generator and a sandbox
- **Evidence quality**: full_paper

## Goal
Select a small high-value subset from a merged pool of public code instruction datasets, and separately establish that several of those datasets only look good because they contain the evaluation benchmark.

## Problem signature
- Modality: code instruction pairs, single- and multi-turn, mixed languages, mixed provenance.
- Data state: 13 public datasets merged into ~2.5M rows, pre-filtered down to a 336K working pool.
- Scale regime: budgets studied from 10K to 160K; the headline configuration selects 40K.
- Model requirement: an 8B-class complexity scorer to train, a 70B-class unit-test generator to train, an embedding model, and a code interpreter.

## Use when
- Rows carry no usable quality metadata and you can afford to compute your own.
- Your pool merges several sources built by different pipelines and you need one comparable ranking across them.
- You suspect benchmark contamination and need a number for it.

## Do not use when
- You cannot execute generated code — the quality dimension is literally a count of passing assertions.
- You cannot host a large test generator; the paper shows test-generation accuracy climbs sharply with scorer size.
- Your pool already carries execution feedback. Then the expensive half is already done and only complexity and diversity remain to compute.

## Required inputs
- **pool**: (instruction, response) pairs from any mix of sources.
- **complexity scorer**: a model that predicts evolution depth from an instruction.
- **unit test model**: generates an executable test program from an (instruction, response) pair.
- **code interpreter**: sandbox to run the generated tests.
- **embedding model**: to embed instructions for the diversity gate.
- **budget Q**: how many rows to select.

## Optional inputs
- **alpha**: weight between normalised complexity and normalised quality. The paper defines it but never reports the value it used.
- **tau**: nearest-neighbour distance threshold for the diversity gate.
- **evaluation set**: needed only for the leakage measurement.

## Outputs
- **selected subset D** of size Q.
- **per-row complexity and quality scores**, reusable across budgets.
- **TLI per source dataset**: an n-gram leakage index against the evaluation set.

## Assumptions and prerequisites
- Good rows are complex, correct, and mutually distinct — the Deita hypothesis, carried over to code.
- "Complexity" is learnable from how many Evol-Instruct rounds an instruction survived.
- Passing generated tests is a better proxy for response quality than asking a language model to score the response.

## Procedure
1. **Measure leakage before you measure anything else**
   Action: Compute the Test Leakage Indicator for each source against your evaluation set: n-gram both sides; for each test sample take the maximum fraction of its n-grams shared with any single training row; average those maxima over the test set.
   Why: Ranking sources by benchmark accuracy before cleaning ranks the contamination, not the data.
   Note: The clean baseline sat near 5%; the offenders exceeded 30%. Cleaning them back to 5% removed under 4% of rows in each case, so a tiny edit can move a benchmark a lot.
2. **Build a working pool you can afford to score**
   Action: Merge the sources, then reduce: keep the academic datasets whole, add the longest 200K rows, add the top 200K by complexity score, then deduplicate. The paper landed at 336K.
   Why: Running a 70B test generator over 2.5M rows is not affordable; this is cost control.
   Note: It biases the pool toward long and complex rows before selection begins, so the reported gains sit on top of that bias rather than replacing it.
3. **Train the complexity scorer**
   Action: Take a small seed instruction set, evolve it with in-depth Evol-Instruct prompting for M rounds, label each instruction with its round index, then fine-tune a model to regress that index from instruction text alone.
   Why: The round index is a free ordinal label for how much complexity was deliberately added.
   Note: The paper evolved Code-Alpaca over 4 rounds with ChatGPT and trained an 8B instruct model for one epoch. For multi-turn rows, score each turn and sum — that is what makes multi-turn refinement data dominate the top of the complexity ranking.
4. **Train the unit test model and score response quality**
   Action: Fine-tune a base model on rows pairing question, solution, and tests (6K TACO rows on a 70B base). At inference, prompt it for 12 test cases per pool row, execute them, and take the number passed as the quality score.
   Why: Execution grounds the score in behaviour instead of in a judge's opinion.
   Note: Scale matters more here than anywhere else in the method — test-generation accuracy rose from about 65% to 79% across model sizes, with the 70B version landing within two points of GPT-4.
5. **Combine complexity and quality into one ranking**
   Action: Normalise both scores, compute s = alpha*c' + (1-alpha)*q', and sort the pool by s descending.
   Why: A single sorted list is what the diversity walk consumes.
   Note: The paper never states its alpha. Sweep it, and check both endpoints — the ablation shows quality adds on top of complexity, so neither pure-complexity nor pure-quality is safe.
6. **Walk the sorted list behind a diversity gate**
   Action: Iterate from the top. Add a row to D only when the embedding distance from its nearest neighbour already in D is below tau. Stop at Q or at the end of the pool.
   Why: The top of a quality ranking clusters; without the gate the budget fills with near-duplicates.
   Note: The gate admits when distance < tau, which reads backwards at a glance. With the paper's 8B-base embeddings and tau = 0.945 it admits most rows and rejects only near-identical ones.

## Parameters to set
- **tau** — Role: Diversity gate threshold. How to set: Calibrate on your own embedding space, not by copying. Default/range: 0.945 with LLaMA3-8B-Base instruction embeddings. Effect: Too tight and the walk exhausts the pool before reaching Q; too loose and the method degenerates to top-k.
- **alpha** — Role: Weight between complexity and quality. How to set: Sweep; the paper does not report its choice. Default/range: 0 to 1. Effect: Both dimensions contributed in the ablation, so either endpoint gives up a measured gain.
- **Q** — Role: Selection budget. How to set: Smaller than you think. Default/range: 10K-160K studied, 40K headline. Effect: The advantage over random is largest at small Q and shrinks as Q approaches the pool size.
- **tests_per_row** — Role: Assertions the test model writes per row. How to set: Fixed for comparability across rows. Default/range: 12. Effect: The quality score is a count out of this number; more tests make it stricter and noisier.
- **embedding_model** — Role: Source of instruction embeddings for the gate. How to set: Any model whose distances you have calibrated tau against. Default/range: LLaMA3-8B-Base hidden states. Effect: Changing the embedding space silently invalidates tau.

## Validation checks
- Compute TLI of your *selected* subset against your evaluation set before training on it, not just of the sources.
- Add the dimensions cumulatively — complexity, then plus quality, then plus diversity — and confirm each step helps. That is how the paper's ablation was run and it is the only way to see a dimension that hurts.
- Check the complexity scorer against instruction length as a baseline; length was a close second in the paper and needs no model.
- Verify the test model's own accuracy on problems with known-good solutions before trusting its pass counts.

## Failure modes
- A solution is only counted correct if it passes every generated test, so the quality score is systematically pessimistic for correct-but-unusual responses.
- N-gram decontamination is incomplete. The paper's own cleaned datasets still scored suspiciously high on HumanEval, and the authors say so.
- The pre-filter to 336K already favours long and complex rows, so part of the measured gain belongs to that step rather than to the scoring.
- Diversity is measured against what has already been selected, so there is no per-row diversity score and the outcome depends on the sort order.
- Complexity favours multi-turn refinement data. If your target is single-turn generation, this axis can pull the mixture off-task.

## Adaptation notes for code data selection
- If the pool already carries execution feedback or a pass rate, drop the test-model step and reuse the column. That removes the only part of the method that needs a large model and a sandbox.
- The diversity gate is a standalone move worth taking on its own: any embedding, any sorted list, one nearest-neighbour threshold, no training.
- Complexity is the only axis needing no execution. When no scorer can be trained, instruction length is a usable stand-in; perplexity is not.
- The leakage check transfers verbatim and costs nothing but n-gram overlap — run it even if you use none of the rest.

## Implementation notes
- Cost is dominated by the quality dimension: one large-model forward pass plus one sandboxed execution per pool row. Complexity is one small-model pass per row; the diversity walk is one nearest-neighbour query per candidate.
- Cache complexity and quality per row. Only the diversity walk depends on Q, so re-selecting at a new budget is cheap.
- Nearest-neighbour search against a growing D dominates the walk; build the index incrementally rather than rescanning D.

## Evidence from the paper
- Several mainstream code instruction datasets carried n-gram overlap with HumanEval far above the ~5% baseline seen elsewhere, exceeding 30%. Removing under 4% of rows to bring them back to baseline dropped their HumanEval scores substantially while their LiveCodeBench scores held steady or slightly improved. Which datasets looked "high quality" changed after cleaning — that is the paper's central negative result.
- The three dimensions are cumulative rather than redundant: at both 40K and 80K budgets, complexity alone beat random, adding quality beat complexity alone, and adding diversity beat that.
- Among complexity measures, the trained scorer ranked first, raw instruction length second, and perplexity was indistinguishable from random selection.
- The unit-test score ranks code better than a language model asked to judge correctness directly: on best-of-N over HumanEval candidates, the test model beat both random choice and GPT-4's direct judgement, even though GPT-4 was more accurate per individual solution.
- Selection is sample-efficient: on LiveCodeBench, 10K selected rows were comparable to a 160K random draw, and 80K matched training on the full pool.
- Composition analysis of what got selected: Evol-Instruct lineage supplies complexity; sources synthesised with test-case verification or with a stronger response model supply quality; data harvested from the real world (git commits) supplies diversity and only surfaces once the diversity gate is applied.

## Source paper
- **Title**: How Do Your Code LLMs Perform? Empowering Code Instruction Tuning with High-Quality Data
- **Year**: 2024
- **Venue**: arXiv preprint (marked "Working in progress")
- **Paper ID**: arxiv-2409.03810
- **URL**: https://arxiv.org/abs/2409.03810
- **arXiv ID**: 2409.03810v1
