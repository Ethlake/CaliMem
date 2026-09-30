# Magicoder: Empowering Code Generation with OSS-Instruct

## One-line decision
Read this card to understand where a synthetic code pool's rows came from and what their lineage implies about diversity and verification. OSS-Instruct is a data *generation* method; the paper offers no operator that runs over an existing pool.

## Skill metadata
- **Skill type**: instruction-data generation seeded from real source code; a provenance lens for selection
- **Paper kind**: operational-method
- **Actionability**: low if you can only select from an existing pool — the value is diagnostic; high if you are generating a pool and have a teacher model
- **Evidence quality**: full_paper

## Goal
Generate coding problems and solutions by seeding a teacher LLM with random fragments of real open-source code, so the problem distribution inherits real-world variety instead of the model's own priors and a fixed handful of seed tasks.

## Problem signature
- Modality: (problem, solution) pairs across many programming languages.
- Data state: a permissively licensed source corpus with no instructions attached yet.
- Scale regime: 80K seed snippets from 80K documents, yielding about 75K retained pairs.
- Model requirement: a teacher instruct model able to follow a compound three-part prompt; a mid-tier hosted model sufficed, and an open 8x7B model reproduced the effect.

## Use when
- You are generating a pool and want its problem distribution shaped by real code rather than by seed tasks or evolution heuristics.
- You need to explain why one source inside a mixed pool is topically wider than the others.
- You must interpret a provenance field that names OSS-Instruct, Self-Instruct, or Evol-Instruct.

## Do not use when
- You can only select rows from an existing pool. Nothing here is a selection operator; the generation already happened upstream, and the card's use is reading what that implies.
- You have no teacher model available, or no corpus of real source code to seed from.
- Your teacher is weak. The prompt is compound and the paper reports weaker models failing to produce plausible instruction data from it.

## Required inputs
- **seed corpus**: permissively licensed source files. The paper used starcoderdata, which was already decontaminated.
- **teacher LLM**: to turn each snippet into a problem and solution in one call.
- **decontamination rules**: benchmark docstrings, solutions, and prompts to exclude.

## Optional inputs
- **language quota**: how the seed sample is split across languages.
- **a second, orthogonal generation method**: Evol-Instruct data was applied as a subsequent finetuning stage.

## Outputs
- **instruction dataset**: self-contained coding problems paired with solutions.
- **seed linkage**: each row traceable to the snippet that inspired it, which is what deduplication keys on.

## Assumptions and prerequisites
- Real snippets carry structure and vocabulary that a purely synthetic pipeline will not invent on its own.
- The generated problem need not share the seed's language or purpose; the seed is inspiration, not a template.
- Some noise in the generated pairs is tolerable, and removing it is not automatically an improvement.

## Procedure
1. **Sample seeds from real code**
   Action: For each selected source document, cut 1-15 consecutive lines at random as the seed snippet. The paper drew 80K snippets from 80K documents — 40K Python and 5K from each of eight other languages.
   Why: Random windows produce incomplete fragments — a few imports, a class signature, one shell line — which force the teacher to invent surrounding context instead of completing a function.
   Note: One snippet per document. Reusing a document is the mechanism that produces near-duplicate problems, which is why the dedup step keys on the seed.
2. **Prompt for a problem and its solution in a single call**
   Action: Feed a three-part prompt — task description, the snippet, response guidelines — and take back both a self-contained coding problem and its solution.
   Why: Generating both together keeps them consistent, and lets the seed's context improve the solution as well as the problem.
   Note: The paper decoded greedily here on purpose. Diversity is supposed to come from the seeds, not from sampling temperature, and greedy decoding maximises problem-solution agreement.
3. **Deduplicate on identity and on seed**
   Action: Drop samples that are identical, and drop samples that share a seed code snippet.
   Why: Seed reuse is the only duplication channel in the pipeline.
   Note: This is the whole filtering stage. There is no quality scoring, no execution, and no judge anywhere in OSS-Instruct.
4. **Keep the noise you would be tempted to remove**
   Action: Do not filter out partially implemented solutions — rows containing `pass`, `NotImplemented`, and similar markers.
   Why: The authors tested exactly this filter and the model came out slightly worse without those rows.
   Note: Removing them cost about 7K of 75K rows for a small loss, so treat "solution looks incomplete" as a weak negative signal at best.
5. **Decontaminate against the benchmarks**
   Action: Remove problems containing docstrings or solutions from the code benchmarks and prompts from the evaluation sets you care about.
   Why: Standard hygiene, and the only thing standing between a decontaminated seed corpus and a contaminated output.
   Note: Only 9 of 75K rows were removed, because the seed corpus had already been decontaminated. Leakage enters through the seeds, so audit the seed corpus rather than expecting this step to catch much.
6. **Compose with an orthogonal method rather than replacing it**
   Action: Finetune on the OSS-Instruct data, then continue finetuning on an Evol-Instruct dataset.
   Why: The two vary different things — Evol-Instruct deepens instructions it already has, OSS-Instruct widens the space of problems — so the gains stack.
   Note: Applied as sequential stages in the paper, not as a shuffled mixture.

## Parameters to set
- **snippet_length** — Role: Lines cut from each source document. How to set: Randomise within a range rather than fixing it. Default/range: 1-15 lines, uniformly. Effect: Shorter windows force more invention; longer ones drift toward completing the original code.
- **seeds_per_document** — Role: How many snippets are drawn per source file. How to set: One. Default/range: 1. Effect: Above one, the generated problems correlate and the dedup step then throws the work away.
- **language_mix** — Role: Language quota over the seed sample. How to set: Set it to the mix you want out, since it propagates directly. Default/range: about 57% Python in the paper. Effect: Each language block mainly lifts its own evaluation, with real but smaller cross-language transfer.
- **decoding** — Role: Teacher sampling strategy. How to set: Greedy, when seeds are plentiful. Default/range: greedy. Effect: Sampling raises per-seed variety but weakens problem-solution consistency, which is the one thing this pipeline has no filter to repair.
- **teacher_model** — Role: The generator. How to set: Mid-tier is enough; prompt-following ability matters more than benchmark rank. Default/range: a hosted mid-tier instruct model, reproduced with an open 8x7B model. Effect: Too weak and the compound prompt fails; beyond adequate, the student can exceed the teacher anyway.

## Validation checks
- Measure similarity between the generated problems and your evaluation benchmark. OSS-Instruct output should sit further away than Self-Instruct or Evol-Instruct output does; the paper used TF-IDF cosine against HumanEval.
- Check topical coverage by embedding rows against a hand-written category list; the output should spread across categories rather than pile into one.
- Confirm the decontamination step removes very little. A large removal means the seed corpus is dirty, and that is where to fix it.
- Compare against the trivial alternative — finetuning on the raw mined code from the same corpus — before concluding the generation step earned its cost.

## Failure modes
- A weak teacher cannot follow the compound prompt and returns implausible instruction data.
- Reusing seed documents yields correlated problems that identity-based dedup alone will not catch.
- The generated code is often in a different language from the seed, so partitioning rows by seed language mislabels them; partition on the generated content instead.
- No verification of any kind: solutions are neither executed nor judged, so correctness varies row to row and nothing in the pipeline flags it.
- Using the real code directly instead of generating from it actively hurts — mined comment-function pairs from the same corpus degraded the base model.

## Adaptation notes for code data selection
- There is no selection operator here. Use the card to read provenance: a row with OSS-Instruct lineage was seeded by a random real snippet, so expect wider topical spread, real-world vocabulary, and no correctness guarantee.
- Rows with Self-Instruct or Evol-Instruct lineage sit closer to their fixed seed tasks and, by the paper's own similarity measurement, closer to standard benchmarks. The paper did not test selecting a subset of a mixed pool by lineage.
- If a pool's OSS-Instruct rows carry execution or judge metadata, that was added downstream by a different process. Do not attribute it to this method or assume it was applied uniformly across lineages.
- Do not drop rows because the solution looks incomplete. That exact filter was tested here and made things slightly worse.
- Some pipelines keep only the OSS-Instruct *instructions* and regenerate solutions with a stronger model, which breaks the pairing consistency this method relies on. Check which half of the row the lineage field is describing.

## Implementation notes
- Cost is one teacher call per seed snippet, plus deduplication and n-gram decontamination. No execution, no scoring, no second pass over the data.
- The seed corpus carries the load. Starting from an already-decontaminated corpus makes the final decontamination nearly free and keeps leakage out by construction.
- Language balance is fixed once, at seed sampling; there is no later knob to rebalance it short of generating more.
- The student can outperform the teacher, so budget for a good-enough teacher rather than the best available one.

## Evidence from the paper
- Seeding on real snippets moved the generated distribution away from the benchmark: by TF-IDF cosine similarity against HumanEval, OSS-Instruct data was the least similar among the generation methods compared and Self-Instruct the most, so the gains were not from producing benchmark-lookalike problems.
- Generating problems from snippets beat using the snippets directly. Finetuning on an equal number of mined comment-function pairs from the same corpus left the base model flat on Python and worse on multilingual evaluation, while OSS-Instruct data improved both substantially. The authors attribute this to consistency, not format.
- The method is more than teacher distillation: regenerating a 20K subset with a mid-tier open teacher produced a 7B student that beat that teacher on both benchmarks reported.
- Language transfer is real. Training only on the non-Python portion still improved the Python evaluation by about ten points over the base model, and combining both portions was best on Python.
- Retaining partially-implemented, noisy samples scored slightly better than removing them, at 75K rows versus 68K.
- OSS-Instruct composes with Evol-Instruct: finetuning sequentially on both beat either alone, which is the basis for treating them as orthogonal axes rather than competing options.

## Source paper
- **Title**: Magicoder: Empowering Code Generation with OSS-Instruct
- **Year**: 2024
- **Venue**: ICML 2024
- **Paper ID**: arxiv-2312.02120
- **URL**: https://arxiv.org/abs/2312.02120
- **arXiv ID**: 2312.02120v2
