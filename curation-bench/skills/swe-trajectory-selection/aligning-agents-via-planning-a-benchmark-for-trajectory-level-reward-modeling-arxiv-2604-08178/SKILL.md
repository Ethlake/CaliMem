# Aligning Agents via Planning: A Benchmark for Trajectory-Level Reward Modeling

## One-line decision
Use this skill when your outcome label is too coarse to rank rollouts and you need a scorer that judges the whole trajectory, either to pick one before trusting it as a filter or to build the preference pairs that train your own. Avoid it when you expect a ready-to-use trajectory reward model: the paper releases a benchmark and a data recipe, not a trained scorer.

## Skill metadata
- **Skill type**: trajectory-level-scorer-selection-and-preference-data-construction
- **Paper kind**: benchmark
- **Actionability**: high
- **Evidence quality**: full_paper

## Goal
Establish what a trajectory-level reward model consumes and predicts, measure whether a candidate scorer is reliable enough to act as a selection signal at your trajectory lengths, and — if none is — construct the chosen/rejected pairs needed to train one.

## Problem signature
- Modality: text-only multi-turn tool-use trajectories — assistant messages, tool calls, and executed tool responses — over MCP-style tool registries.
- Data state: candidate rollouts with no reliable per-trajectory quality label; the benchmark's own pairs carry judge-panel labels plus a human-audited subset.
- Scale regime: 1,171 preference pairs; trajectories run 2 to 64 turns, mean 10.6 and median 9.0, with total input lengths reaching the tens of thousands of tokens.
- Model requirement: to evaluate a scorer, only inference over the released pairs. To build your own pairs, an execution harness that records tool calls and outputs, several generator models, and a judge panel.

## Use when
- Your pool is outcome-labelled but the label does not separate a grounded solve from a lucky one, and you want a process signal that is not hand-written parsers.
- You are about to use an LLM judge or a scalar reward model as a filter and want its accuracy on whole trajectories before you trust it.
- You are doing best-of-N over rollouts of the same task and need to know which evaluator families actually convert into downstream gain.

## Do not use when
- You want a released trajectory reward model. The paper benchmarks off-the-shelf discriminative RMs, generative RMs, and general LLM judges; it trains and ships none of them.
- Your trajectories are much longer than the benchmark's. The measured accuracy decays with length and, in the extreme tail, several evaluators fell below chance — a scorer validated here can be worse than a coin on a longer rollout.
- Your task is multimodal or multi-agent. The release is English, text-only, single-agent tool traces, and says so.

## Required inputs
- **candidate_trajectories**: full interleaved rollouts — assistant turns, tool calls, and the tool responses that came back — not just the final answer.
- **tool_registry**: names, descriptions, and schemas of the available tools. The evaluator needs it to judge whether a call was valid, necessary, or hallucinated.
- **user_turns**: the multi-turn user messages that define the task and any mid-trajectory constraint changes.
- **evaluator**: the scorer under test — a pointwise scalar RM, a pairwise generative RM, or a general LLM judge.

## Optional inputs
- **rubric**: a family-specific scoring rubric. The release ships the exact prompts it used, on a 1-5 scale with strict JSON output.
- **generator_pool**: several models and sampling configurations, if you are constructing your own candidate pairs.
- **judge_panel**: three or more judges plus a meta-reviewer, if you are labelling your own pairs.

## Outputs
- **evaluator_accuracy**: pairwise accuracy against gold preference labels, broken out by scenario family and by trajectory length.
- **preference_pairs**: chosen/rejected trajectory pairs usable for DPO-style training of a discriminative or generative trajectory reward model.
- **diagnostic_tags**: per-trajectory labels from the rubric — fabrication, redundant calls, blind retry, premature surrender, stale plan — that are themselves a filtering signal.

## Assumptions and prerequisites
- A trajectory-level reward model scores the process, not the outcome. Its input is the whole rollout; its target is which of two rollouts is preferred under criteria like planning quality, tool grounding, recovery behavior, and refusal quality.
- Within a pair, the tool environment and the user intent are held fixed, so the only variable is the agent's behavior. Any length difference between the two comes from the trajectory content alone.
- Some failures are disqualifying regardless of the rest of the trajectory. The rubrics force the minimum score for tool-grounded fabrication and for claiming a tool was used when no call exists.
- Pairwise comparison is the protocol the labels were built and validated under. The same pairs support pointwise use — score each side independently, take the higher — but that is a derived use, not the measured one.

## Procedure
1. **Fix the evaluator's input representation**
   Action: Give every evaluator the same thing: tool registry, full multi-turn user interaction, and the complete interleaved trajectory including tool outputs.
   Why: If evaluators see different context, you are measuring prompt handling rather than judgment.
   Note: The tool registry is shared across both candidates in a pair, so it can be serialized once as a common prefix. That amortizes a large and constant share of the token cost and removes a spurious length difference between the two sides.
2. **Score under a pairwise protocol with order swapping**
   Action: For pairwise evaluators, run each pair twice with the candidates in both orders and average correctness. Pointwise scalar RMs score each trajectory alone and need no swap.
   Why: Pairwise judges have positional bias; without the swap you cannot tell preference from position.
   Note: The two protocols fail differently with length. Concatenating two full trajectories doubles a pairwise judge's context, which is why pairwise judges collapse harder than pointwise RMs as trajectories grow.
3. **Read accuracy per family, not only the average**
   Action: Break results out by scenario family — safety refusal, tool-irrelevance or unavailability, complex planning, robust error recovery — and by planning horizon and difficulty.
   Why: No evaluator in the paper dominated every family; the best overall was not the best on safety or on tool-irrelevance.
   Note: The families are not equally hard for the same reasons. Open scalar RMs sat near chance on safety while being competitive on error recovery, where explicit error logs give them something concrete to read.
4. **Stratify by length before trusting any number**
   Action: Bin your own trajectories by input length and turn count and read the evaluator's accuracy inside your bin.
   Why: Length is the dominant failure axis. Accuracy is stable on short contexts, degrades through the middle, and in the extreme tail several evaluators drop below chance.
   Note: The turn-count pattern is not monotone — accuracy peaked in a middle band before falling in the long tail — so an average over a mixed pool hides both ends.
5. **If no available scorer is good enough, build pairs and train one**
   Action: Seed from tasks with real tool environments and executed responses. Re-run rollouts under more than one agent runtime, varying base model, system prompt, temperature and seed, to get natural successes and natural mistakes in the same environment.
   Why: Natural rollouts are what keep the negatives realistic; the paper's pool is dominated by them, with perturbations added only to widen coverage of specific failure modes.
   Note: Discard malformed traces, hard execution failures and degenerate cases first, and compute total tokens, tool-token ratio and turn and call counts up front — those features are what the later stratification runs on.
6. **Manufacture hard negatives that superficial cues cannot reject**
   Action: Add rule-based perturbations with deterministic edits (drop or swap a constraint, corrupt a dependency, substitute a near-neighbour entity, inject an unnecessary call, hallucinate an unavailable tool, blind-retry after an error). Then generate near-misses by taking top-scoring trajectories and editing only the assistant-visible text — preserving the recorded tool calls and outputs — to degrade exactly one factor.
   Why: A negative that is longer, sloppier, or worse formatted teaches the scorer to read style. The point is to isolate the semantic failure.
   Note: Discard an edited candidate if the edit contradicts the recorded tool outputs unintentionally, changes the user request, or introduces a formatting or length artifact. Generating near-misses only from high scorers is also the cost control: it keeps the expensive edit budget small.
7. **Label with a judge panel and an independent post-check**
   Action: Score every candidate with three judges under the family rubric, aggregate by median score and majority-vote tags, and send disagreements to a meta-review pass — large score spread, conflicting critical tags, or ties. Discard whatever stays ambiguous. Then pair a high scorer against a lower-ranked one, and confirm the direction with a separate pairwise judge pass, keeping only consistent pairs.
   Why: Single-judge labels inherit that judge's biases; the meta-review and post-check are the two places the pipeline throws data away rather than guessing.
   Note: Keep the generator set disjoint from the judge set, or a judge scores its own output. Balance the score gaps deliberately: near-misses with a gap of one and clearly separable pairs with a gap of two or more are different training signals, and the mix is a curriculum knob.

## Parameters to set
- **judge_panel_size** — Role: how many judges score each candidate before aggregation. How to set: enough that a median is meaningful and a tie is informative. Default/range: 3 in the paper, aggregated by median score and majority-vote tags. Effect: sets label reliability and dominates labelling cost, which scales as seeds x candidates x judges.
- **meta_review_trigger** — Role: when a case escalates instead of taking the aggregate. How to set: fire on large disagreement, on conflicting critical tags such as safety or tool-grounding violations, and on ties. Default/range: the paper escalates when the score range reaches 2 on its 1-5 scale. Effect: tightens labels at the cost of discarding whatever stays ambiguous afterwards.
- **pair_score_gap** — Role: difficulty of a constructed pair. How to set: keep both bands and report them separately. Default/range: a gap of 1 for near-miss pairs, 2 or more for clearly separable ones. Effect: near-miss pairs are where evaluators actually differ; easy pairs inflate accuracy without discriminating.
- **negative_source_mix** — Role: how negatives are produced. How to set: let natural rollouts dominate and use synthetic negatives to fill gaps in failure-mode coverage. Default/range: the paper's pool is about 70% natural rollouts, 22% minimal-edit perturbations, 8% rule-based injections. Effect: over-synthesizing produces artifact-prone negatives; the paper declines to balance families uniformly for this reason.
- **length_bins** — Role: the stratification you report accuracy over. How to set: bin by both total input tokens and turn count; they are not interchangeable. Default/range: the paper reports turn bins up to 31+ and flags an extreme tail beyond 32k tokens. Effect: determines whether you notice the collapse before you rely on the scorer.

## Validation checks
- Audit a stratified subset with two independent human annotators and a third for adjudication. The paper's pre-adjudication agreement ran from 0.71 to 0.86 across families, which is what makes the labels usable as gold.
- Check accuracy against chance per bin rather than overall — an evaluator can average well above chance and still sit below it on your longest trajectories — and confirm your negatives are not separable by length or formatting alone, which a trivial length classifier will tell you in one run.
- Validate downstream rather than only on the benchmark. The paper reranked four sampled trajectories per task on an external function-calling benchmark and found benchmark accuracy tracked the downstream gain: the strongest evaluator moved the overall score from about 48.7 to 55.1 against a 61.5 oracle, while the weakest was indistinguishable from picking at random.

## Failure modes
- Effort bias: judges reward unnecessary tool calls and penalize efficient direct answers, and they credit the mere presence of a retry without checking whether it changed anything. Both let an agent inflate its score by padding the trajectory rather than improving it.
- Compliance inertia: in long episodes, a final safety violation goes unpenalized when it follows a run of benign, helpful turns.
- Stale-constraint blindness: when the user changes the request mid-trajectory, weak judges reward completed calls from the original plan over adherence to the new intent.
- Context collapse: past the extreme length tail, pairwise judges degrade sharply and several fall below random selection.
- Using a general LLM as an absolute pointwise reward source in a training loop is the use the paper's discussion warns is most fragile, because the comparative context that makes these judges reliable is exactly what pointwise scoring removes.

## Adaptation notes for SWE trajectory selection
- The unit already matches: one row is one whole rollout, judged as a whole. That is the property a selector needs when the only label is a test-suite outcome, which is binary and says nothing about how the patch was reached.
- Length is the transfer risk, and it is severe. This benchmark's trajectories average about ten turns; a coding-agent rollout over a repository routinely runs far longer and carries much heavier tool output. The measured collapse past the long tail means a judge scored well here may be operating below chance on your rows. Measure in your own length band before using it as a filter, and prefer pointwise scalar scoring over pairwise concatenation when rows are long, since it degrades more gently.
- Two of the four families port directly and two mostly do not. Complex planning and robust error recovery map onto real coding-agent behaviors — redundant calls after a successful read, a plan left stale by new test output, retrying a failing command unchanged. Safety refusal and tool-irrelevance rarely arise once the task is "make the tests pass".
- Port the rubric's shape, not just its criteria. The hard-failure rule — fabrication forces the minimum score regardless of everything else — survives the move to code better than any weighted average would, because a rollout that claims a command's output without having run it is unusable as a demonstration whatever else it did. The redundancy definition is equally liftable and directly implementable on a coding log: a call is redundant when a prior successful response already supplied the information and the agent re-issues the same call with the same semantic arguments, and not redundant when the prior call errored or the user asked for a refresh — that exception is what stops a parser from punishing legitimate retries.
- For selection specifically, the reranking result is the relevant one: scoring N rollouts of the same issue and keeping the best is the pattern the paper validated end to end, and it keeps the evaluator inside the pairwise regime where it is strongest. Scoring rows from different issues against each other is the harder pointwise use, and the paper's own caution applies to it.
- Do not expect to skip building data. The released pairs are MCP tool traces, not repository work; they can select and calibrate an evaluator, but a scorer trained on them has never seen a diff. The construction pipeline is the transferable artifact, and running it on your own pool requires an execution harness that records calls and outputs plus a judge panel — neither of which is free.

## Implementation notes
- The public release is fully offline: recorded trajectory pairs, tool registries, prompts and configs, and evaluation scripts, with no tool re-execution or external service needed. Code is Apache 2.0 and data CC BY 4.0.
- Judge-call cost scales as seeds x candidates x panel size, plus a smaller pairwise post-check term; pointwise scoring pays the registry plus one trajectory per call, pairwise post-check pays the registry plus both. Serialize the tool registry once per seed and reuse it as a shared prefix across every call for that seed; beyond the token saving it removes variance from differing tool-token ratios. The pipeline parallelizes across seeds, rollout models, sampling seeds and judge models with no interaction between them, so throughput scales close to linearly with workers.
- Adding a new task family needs only three pieces: a rubric naming the hard failures, a taxonomy of realistic failure modes to drive negative construction, and a post-check prompt comparing two trajectories under that rubric. Adding a new tool environment needs only a registry and a harness that records calls and outputs.
- Rubric outputs are strict JSON with a score, a primary label, per-episode analysis carrying evidence message indices, and boolean flags. Keep the flags: they are a filtering signal on their own, independent of the scalar.

## Evidence from the paper
- The benchmark is 1,171 pairwise preference instances over four scenario families, built from natural multi-model rollouts plus rule-based and minimal-edit perturbations, labelled by a three-judge panel with meta-review and confirmed by an independent pairwise post-check. Human audit on a stratified subset gave inter-annotator agreement from 0.71 to 0.86.
- Every evaluator family struggled. Across discriminative scalar RMs, generative RMs, and general LLM judges, the best macro-average was just under 70%, and no model led on all seven splits — the best overall was not the best on safety or on tool-irrelevance, which the authors read as evidence the families measure different capabilities. Scale helps scalar RMs without settling the comparison: the largest one evaluated became competitive overall, while a mid-sized one stayed far behind similarly sized judges.
- Length, not family, is the sharpest axis. Accuracy is stable on short contexts and degrades as trajectories grow; in the extreme tail beyond 32k tokens several evaluators fall below chance. Pairwise LLM judges collapse hardest, pointwise scalar RMs decay more smoothly, and the gap between them widens at the highest turn counts.
- Open scalar RMs clustered near chance on safety refusal while matching the best judges on error recovery, where explicit error logs give a discriminative model something concrete to read.
- Benchmark standing predicted downstream usefulness. In a best-of-4 reranking test on an external function-calling benchmark with a fixed base agent, the strongest evaluator lifted the overall score by several points toward the oracle ceiling while the weakest performed like random selection.
- The qualitative error analysis names four reproducible judge biases — rewarding padded tool use, letting accumulated helpfulness mask a late safety violation, preferring a completed stale plan over an updated intent, and crediting a retry without checking that it changed anything. The paper's stated implication is that these judges are least reliable in exactly the pointwise, absolute-score role that RL loops put them in.

## Source paper
- **Title**: Aligning Agents via Planning: A Benchmark for Trajectory-Level Reward Modeling
- **Year**: 2026
- **Venue**: ACL 2026 main conference; arXiv preprint (cs.AI)
- **Paper ID**: arxiv-2604.08178v2
- **URL**: https://arxiv.org/abs/2604.08178
- **arXiv ID**: 2604.08178v2
