# SelfCodeAlign: Self-Alignment for Code Generation

## One-line decision
Use this skill when candidate code responses can be executed against tests and you want correctness, not a judge score, to decide which rows survive; avoid it when the rows carry no runnable code or you have no sandbox.

## Skill metadata
- **Skill type**: execution-validated instruction data construction
- **Paper kind**: operational-method
- **Actionability**: high for the validation half (filtering); the generation half needs a base code LLM you can run
- **Evidence quality**: full_paper

## Goal
Build code instruction-tuning data whose responses are verified by running self-generated tests in a sandbox, so that instruction-response consistency is established by execution rather than asserted by a teacher model.

## Problem signature
- Modality: natural-language coding instructions paired with code responses; Python throughout the paper.
- Data state: instructions with one or more candidate responses; tests either already attached or generated alongside the response.
- Scale regime: 5.36M docstring-bearing seed functions pruned to 249k seeds; 74k validated pairs in the main dataset; ablations at 37k seeds.
- Model requirement: generation needs a base code LLM (3B-33B demonstrated). Filtering alone needs only an interpreter and a sandbox.

## Use when
- Rows contain self-contained code that runs without network or private fixtures.
- You can build or reuse a container with the pool's common libraries installed.
- You want a hard, model-free signal to break ties among candidate responses.

## Do not use when
- The pool is conceptual, multi-file, or otherwise not executable in isolation.
- No sandbox is available: the code being validated is untrusted and arbitrary.
- Coverage of rare or long-context tasks matters more than per-row correctness.

## Required inputs
- **candidate_rows**: instruction plus one or more candidate code responses.
- **tests**: executable assertions per response, either already in the row or generated with it.
- **sandbox**: isolated runtime with the interpreter and the libraries the pool uses.
- **timeout_policy**: per-execution wall-clock limit, since generated code can hang.

## Optional inputs
- **seed_corpus**: permissively licensed functions used to seed instruction generation.
- **base_model**: the model used for concepts, instructions, responses, and tests when generating rather than filtering.

## Outputs
- **validated_subset**: rows whose response passed its own tests.
- **execution_record**: per-row pass/fail, error class, and runtime.
- **discarded_pool**: failing responses, which the paper keeps as potential negatives rather than deleting.

## Assumptions and prerequisites
- A response that passes its own tests is more likely correct than one that does not.
- Self-generated tests are imperfect but informative in aggregate; the paper flags erroneous tests as an open problem.
- Seed quality propagates: instructions inherit the concepts of the snippets they were built from.

## Procedure
1. **Extract seed functions**
   Action: Parse a permissive code corpus with Tree-sitter and keep top-level functions that have a docstring.
   Why: Docstrings supply the natural-language half and mark code someone bothered to describe.
   Note: Only about 20% of Python functions in the wild carry any docstring, so budget for a large parse to get a modest seed set.
2. **Filter seeds for quality**
   Action: Re-infer lost imports with autoimport, drop functions matching benchmark prompts or solutions by substring, keep only functions with a value-returning return, type-check with Pyright, drop poor docstrings, and near-deduplicate with MinHash-LSH at Jaccard 0.5.
   Why: Each rule removes a failure the downstream steps cannot repair.
   Note: The return-value rule exists to serve validation, not style: a function returning nothing yields tests with no interesting expected value. The docstring filter used a 15B model as a binary classifier, so it is the one step needing a model offline.
3. **Extract coding concepts from each seed**
   Action: Prompt the base model to list the programming concepts present in the seed function.
   Why: Concepts decouple the instruction from the seed's literal text.
   Note: The paper used eight-shot prompting here; generating instructions directly from seeds was measurably worse because a raw snippet in context is out of distribution for a base model.
4. **Generate instructions from concepts**
   Action: Prompt the base model for a new coding task conditioned on the concepts plus a randomly sampled difficulty (easy/medium/hard) and category (function/class/program).
   Why: Random attributes spread the pool across difficulty and shape instead of tracking the seed distribution.
   Note: Attributes are sampled, not inferred, which is what keeps hard and class-level tasks from being crowded out.
5. **Sample responses paired with tests**
   Action: For each instruction, sample multiple outputs in the format (response, tests), one-shot prompted so the response and its tests are concatenated in the exemplar.
   Why: Tests written next to the response are what make the row checkable later.
   Note: Multiple samples per instruction is the mechanism that makes filtering affordable — one sample per instruction leaves nothing to fall back on when it fails. The paper sampled at temperature 0.7 and limited generation to a window of about 3000, which it says skewed its pool toward medium-sized samples.
6. **Execute in a sandbox**
   Action: Run each (response, tests) pair inside a Docker execution server carrying the pool's common libraries, serving requests in parallel.
   Why: Execution is the only signal here that is not another model's opinion.
   Note: A hard timeout is not optional; generated code loops. Parallel workers matter more than GPU here, since this stage is CPU-bound.
7. **Keep passing rows, one per instruction**
   Action: Discard responses falsified by their tests; for each instruction retain one passing response, chosen at random among those that passed.
   Why: Retaining several passing responses for one instruction re-weights that instruction rather than adding coverage.
   Note: Random choice among passers, not longest or first, is what the paper did; it avoids a length or ordering bias entering through the tiebreak.
8. **Fine-tune on the validated subset**
   Action: Train on the surviving instruction-response pairs.
   Why: This is the step the filtering was for.
   Note: The paper trained with a batch size of 64 and sequence truncation at 1280 tokens, at a lower learning rate for self-generated data than for data from another model.

## Parameters to set
- **responses_per_instruction** — Role: How many candidates compete for the one kept slot. How to set: High enough that most instructions retain a passer. Default/range: The paper says "multiple" and does not state the count. Effect: More candidates raise instruction survival and execution cost together.
- **sampling_temperature** — Role: Diversity of responses and tests. How to set: Balance diversity against pass rate. Default/range: 0.7 throughout the paper's generation pipeline. Effect: Higher values widen the pool but lower the fraction that passes.
- **execution_timeout** — Role: Cap on a single sandboxed run. How to set: Well above the slowest legitimate row. Default/range: Not stated in the paper; set from a pilot run. Effect: Too tight and correct-but-slow rows are silently labelled failures.
- **dedup_threshold** — Role: Near-duplicate cutoff on seeds. How to set: MinHash with LSH. Default/range: Jaccard 0.5, the StarCoder pre-training setting. Effect: Lower thresholds cut redundancy and coverage together.
- **selection_rule** — Role: Which passing response to keep. How to set: Uniform random among passers. Default/range: One per instruction. Effect: Keeping several passers duplicates instructions instead of broadening the pool.

## Validation checks
- Compare the passing subset against a random subset of equal size; the paper's whole case rests on that comparison.
- Also train on failing rows only. If that does not underperform, the execution signal is not being read correctly.
- Track the per-response pass rate; a rate near 0% or 100% usually means the sandbox is misconfigured, not that the pool is uniform.

## Failure modes
- Generated tests can be wrong; a wrong test discards a correct response and admits a response that matches the wrong test. The paper names this as unresolved.
- Weak tests pass trivially, so execution filtering degrades toward no filtering.
- Filtering favors short, self-contained, easily testable code and thins out long-context work; the paper reports its own distribution skewed toward medium-sized samples.
- Instructions whose candidates all fail vanish entirely, and they are disproportionately the hard ones.

## Adaptation notes for code data selection
- The transferable half of this pipeline is validation, not generation. A reader who cannot synthesize new rows can still take an existing pool, run whatever code and assertions each row contains, and keep the rows that pass. Say this plainly to yourself before importing anything else from the paper.
- Where a pool row has code but no tests, the signal degrades to "does it parse, import, and run": weaker than the paper's, still model-free and still discriminative.
- The seed filters transfer directly as row filters: type-checking, benchmark-substring decontamination, docstring quality, and near-deduplication apply to pool rows as readily as to seed functions.
- The paper's ablation compared passing rows against random rows drawn from the same generator. Selecting from a foreign pool is a different setting, and the margin should not be assumed to carry over.

## Implementation notes
- End-to-end generation from 37k seeds on 4xA100 ran roughly 6-12 hours for 3B-15B models and about 83 hours for a 33B model; filtering an existing pool avoids all of it.
- Execution is CPU-bound and parallelizes cleanly; run the sandbox as a server accepting concurrent requests.
- Cache execution results keyed by response hash — re-running the sandbox is the expensive mistake in this pipeline.
- Keep the failures rather than deleting them; the paper flags them as usable negatives for preference training.

## Evidence from the paper
- Execution filtering was tested directly: keeping only passing responses beat pairing each instruction with a random unfiltered response, and beat it even when the random condition carried 1.8x more data. Pairing instructions with failing responses was worst of all, which is the sign check that the signal is real.
- The filter is aggressive. Of randomly drawn responses only about 24% passed their tests, and the passing set retained 15.6k of 27.7k instructions — roughly half the instructions kept anything at all.
- The concept-extraction hop earned its place: generating instructions straight from seed snippets was the weakest variant tested, and high-quality filtered seeds beat random snippets by a smaller margin.
- Self-generated, execution-validated data outperformed distillation of responses from a much stronger proprietary model on the same instructions, which the authors read as post-validation compute substituting for teacher strength.

## Source paper
- **Title**: SelfCodeAlign: Self-Alignment for Code Generation
- **Year**: 2024
- **Venue**: NeurIPS 2024
- **Paper ID**: arxiv-2410.24198v2
- **URL**: https://arxiv.org/abs/2410.24198
- **arXiv ID**: 2410.24198v2
