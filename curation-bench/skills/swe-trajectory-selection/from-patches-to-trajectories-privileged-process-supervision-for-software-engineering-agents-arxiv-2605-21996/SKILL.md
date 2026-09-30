# From Patches to Trajectories: Privileged Process Supervision for Software-Engineering Agents

## One-line decision
Use this skill when every instance carries a developer-authored reference patch and a runnable test suite and you can generate fresh rollouts, so trajectories can be built grounded and short at once. Avoid it when you can only rank trajectories you already hold, because the privileged signal enters at construction time and nothing downstream recovers it.

## Skill metadata
- **Skill type**: privileged-signal-trajectory-construction
- **Paper kind**: operational-method
- **Actionability**: medium
- **Evidence quality**: full_paper

## Goal
Turn the discarded reference patch into per-step process supervision by distilling it into a latent prerequisite graph, then realize trajectories that maximize graph progress subject to being as short as possible — without the patch ever appearing in what the student sees.

## Problem signature
- Modality: ReAct-style agent trajectories over code repositories with a fixed tool set (file viewing, shell execution, code editing).
- Data state: instances carrying issue text, repository at the pre-fix commit, sandboxed environment, test suite, and reference patch. Trajectories are generated during curation, not taken as given.
- Scale regime: a few thousand instances (paper curated 1.8k from a 2,438-instance pool).
- Model requirement: a teacher policy to roll out; the same backbone serves as proposer, critic, curator and judges; a student with an extended context window.

## Use when
- Every instance ships a reference patch. The privileged signal comes from the gold patch and from nothing else in the pipeline.
- You can execute the repository: node establishment requires matching an action to an unlocker and reading what it returned.
- Instances where the teacher fails matter to you — this recovers supervision from them, which outcome filtering silently discards.

## Do not use when
- Your pool holds finished trajectories and no gold patch. Then only the *shape* of the objective transfers — score steps for grounded progress, and among trajectories clearing an effectiveness floor prefer the shortest — while the method itself does not, because both the graph and the effectiveness score are defined against the patch.
- Issues have no maintained CI. The paper names reference patch plus executable test suite as a hard requirement and points to surrogate verifiers as unexplored future work.
- Curation compute is tight: the pipeline costs on the order of hundreds of GPU-hours per few thousand instances.
- You need per-instance guarantees. The non-leakage critic and both judges are LLM-instantiated; the paper states their correctness is empirical in aggregate, not formal.

## Required inputs
- **instance_bundle**: issue description, repository at the pre-fix commit, sandboxed environment exposing file view, shell and edit tools, and the issue's test suite.
- **reference_patch**: the oracle. Consumed by curation, never shown to the student.
- **teacher_policy**: generates blinded continuations conditioned only on the non-oracle bundle.
- **proposer_agent** and **critic_agent**: build and prune the process graph.
- **establishment_verifier** and **groundedness_judge**: LLM judges over trajectory prefixes, plus a deterministic regex entity extractor over file paths and identifiers.

## Optional inputs
- **length_metric**: response-token mass or step count, for the shortest-segment rule.
- **outcome_filtered_pool**: the rejection-sampling baseline, for the size-matched and compute-matched controls.

## Outputs
- **process_graph**: per instance, a DAG whose nodes are contextual facts or solution milestones, each carrying a natural-language statement, a type tag, and an explicit unlocker — the environment interaction that would surface it.
- **curated_trajectory**: a blinded rollout with at most one curator edit per committed segment, admitted only if its final patch passes the tests.
- **sft_dataset**: prefix-response pairs from the curated trajectories. The patch appears nowhere in them.

## Assumptions and prerequisites
- Each line of the reference patch implicitly testifies to the file paths, runtime behaviors and conventions a solver had to uncover before the edit becomes derivable. That is what makes it usable as process supervision rather than only as an answer key.
- Effectiveness and length are in direct tension: cautious exploration lengthens trajectories, aggressive shortening invites unsupported leaps. Curation is therefore posed as a bi-objective program, not a single score.
- Conditioning generation directly on the patch would leak it into the prefix; mediating through the graph is what prevents that.

## Procedure
1. **Split the instance into oracle and non-oracle bundles**
   Action: Issue text, repository and environment are what any solver may consume; the reference patch and test suite form the oracle bundle available only to the curation procedure.
   Why: The entire method rests on the asymmetry — curation sees the patch, the student never does.
   Note: This split is a discipline, not a mechanism. The groundedness and premature-establishment checks later are what actually enforce it inside a trajectory.
2. **Distill the patch into a process graph**
   Action: Run a proposer-critic loop. The proposer adds nodes that close the remaining logical gap to the patch, each annotated with a candidate unlocker. The critic deletes any node whose unlocker is not motivated by the nodes already present and returns feedback. Stop at a fixed point, at two consecutive empty proposals, or at a round cap. A deterministic post-pass draws prerequisite edges into a DAG.
   Why: The graph must be sufficient (issue, repository and nodes together make the patch derivable), non-leaking (each unlocker is conceivable from the issue, repository and predecessors alone), and feasibly ordered (realizable through ordinary tool calls).
   Note: The critic's canonical ordering rule — no edit node before its motivating root-cause-analysis and fix-plan nodes — is what stops the graph collapsing into a restatement of the patch. Node types are contextual facts, whose unlockers are static (a read, a repository-wide grep) or dynamic (running a test or probe), and solution milestones (reproduction script, analysis, plan, edit, validation).
3. **Define per-step progress against the graph**
   Action: A node counts as established when some action matches its unlocker requirement and an LLM verifier, reading only the visible prefix, judges the observations entail the node's statement. The available frontier is the unestablished nodes whose predecessors are all established. Per-step progress is newly established nodes over frontier size, multiplied by an indicator that hard-zeros the step if anything newly established was not on the frontier.
   Why: Reward coverage in dependency order, and give zero credit for reaching a milestone before the facts it presupposes.
   Note: Restricting the verifier to the prefix, rather than letting it probe the repository, is deliberate — establishment must reflect what the trajectory surfaced, not what is knowable in principle.
4. **Sample blinded candidates, then mutate each once**
   Action: At each window draw several fixed-length continuations from the teacher conditioned only on the visible prefix, each in its own sandbox copy. For each seed the curator may pick one position and one frontier node, propose a replacement response aimed at that node's unlocker, roll the sandbox back to that step, execute it, and regenerate the suffix from the blinded teacher. The pool is the pure seeds plus their single-edit variants.
   Why: Seeds keep every candidate on-prefix and on the student's own distribution; a pure seed may miss the next available node, and one edit makes the pool steerable by the graph without abandoning that distribution.
   Note: Exactly one edit, for two reasons — any effectiveness-or-length gap between a seed and its variant is then attributable to that edit, and every committed action stays a blinded action up to one rewrite, bounding drift from what the student will face. Per-candidate sandbox snapshot and rollback is not optional: seeds run tests, edit files and install packages.
5. **Gate the mutated step for groundedness**
   Action: A symbolic referential-integrity check requires every repository entity the mutated step names — file paths, identifiers, function and class names — to have already appeared in an observation in the prefix. A separate LLM judge decides whether the step's reasoning is entailed by those observations. Both must pass; failure sends the candidate's effectiveness to zero.
   Why: The cheap symbolic pass catches concrete entity leakage; the judge catches semantic leaps that are syntactically grounded but logically unsupported.
   Note: The gate inspects only the mutated step, since blinded seeds are on-prefix by construction, while the premature-establishment indicator inside the progress score covers the rest of the segment. Disjoint scopes — neither check substitutes for the other.
6. **Commit the shortest segment above the floor, then replan**
   Action: Segment effectiveness is the summed per-step progress times the binary groundedness gate. Among candidates clearing the per-window floor, commit the shortest; if none clears it, fall back to the most effective candidate. Append only the first half of the committed segment, then replan from the extended prefix.
   Why: This is an epsilon-constraint scalarization of the bi-objective program, applied window by window because the space of trajectories cannot be searched exhaustively.
   Note: The half-segment stride exists to avoid locking in a stale suffix — consecutive windows overlap by half their length. Per-window floors must sum to the intended trajectory-level floor, or the greedy commits stop realizing the global rule.
7. **Verify the terminal patch and admit**
   Action: Terminate when the agent submits, then discard the trajectory if its patch fails the test suite.
   Why: The graph shapes the process; the test suite still decides admission.
   Note: This is the one place the old outcome filter survives. Process supervision is layered on top of it, not offered as a replacement.

## Parameters to set
- **window_length** — Role: how many steps a candidate segment spans. How to set: large enough that a coherent behavior fits, small enough to sample several candidates. Default/range: 10 ReAct steps. Effect: longer windows give the curator more room per commit at higher sampling cost.
- **commit_stride** — Role: how much of a committed segment is appended before replanning. How to set: half the window. Default/range: 5 with a window of 10. Effect: a full-length stride locks in suffixes the curator can no longer revise.
- **seeds_per_window** — Role: candidate pool size, and the dominant curation-compute knob. How to set: a small number plus at most one mutation each. Default/range: 2 seeds, at most 4 candidates per pool. Effect: more seeds widen the local Pareto front and multiply rollout cost.
- **effectiveness_floor** — Role: the epsilon-constraint the shortest-segment rule operates under. How to set: as a fraction of the currently available frontier. Default/range: half the available frontier, at least one node. Effect: a higher floor buys grounded progress at the price of length; a lower one lets shortness dominate and admits thin segments.
- **proposer_critic_round_cap** — Role: bounds graph distillation. How to set: leave the fixed-point and empty-proposal stops as the usual exits and treat the cap as a backstop. Default/range: 6 rounds; the paper reports 96% of instances converged by round 3.

## Validation checks
- Test that the graph carries real prerequisites rather than a paraphrase of the patch: progressively disclose it to a blinded solver and watch the resolve rate rise, and check that incidental graph coverage by unguided rollouts correlates with their success.
- Compare curated trajectories to their outcome-filtered counterparts on the same instances, for length and for redundant re-viewing of file ranges already seen.
- Control for scale by subsampling the curated set to the baseline's size. If the size-matched set does not already win on both axes, the gain is data volume, not trajectory quality.
- Control for compute by redirecting the curation GPU-hours into additional teacher rollout passes and retraining on the aggregate.

## Failure modes
- Drop the groundedness gate and the student internalizes the same unjustified leaps: the paper's ablation shows a several-point resolve-rate drop on both student sizes.
- Replace the shortest-above-floor commit with a random pick among equally effective candidates and trajectories grow — and resolve rate slips too, so the shorter trajectories were carrying less imitation noise, not merely costing less.
- Outcome filtering alone retains rollouts that exhaust the iteration budget and trip the test suite without a normal finish, and rollouts that re-view content they already saw. Both survive a binary terminal verifier untouched.
- The graph, the leakage critic and both judges are LLM-instantiated; a weak judge quietly degrades every downstream score.
- Scope is unvalidated outside the OpenHands scaffold and the Qwen2.5-Coder student family.

## Adaptation notes for SWE trajectory selection
- If your pool is fixed, read this as an objective rather than a pipeline. The transferable part is the bi-objective target: among trajectories that clear an effectiveness floor, prefer the shortest. Length is directly measurable from a stored rollout; effectiveness is not, without the patch.
- The privileged signal is the gold patch and nothing else. Rows carrying only an instance id, a resolved flag, a model name and the trajectory text cannot support graph distillation or the progress score — the paper's own limitations name reference patch plus executable test suite as the prerequisite.
- Two of the paper's measurements do survive into pure selection, computable from the log alone: trajectory length in steps or response tokens, and redundant exploration as the fraction of file-viewing actions whose visible range is fully covered by an earlier view in the same trajectory. Both moved in the direction the method intended, in the supervision data and in the trained student's own rollouts.
- The groundedness idea has a model-free shadow worth stealing: the symbolic referential-integrity check is a deterministic regex pass over file paths and identifiers, and it flags stored trajectories as readily as candidate ones — a step that names a file it has never observed is a ranking signal, not just a construction guard.
- A large share of the paper's gain comes from instances the teacher never solved, which no selection procedure can reach. A reader who cannot generate rollouts should expect only the per-trajectory-quality portion, which the paper isolates with its size-matched control.

## Implementation notes
- Curation cost: about 226 GPU-hours over 1.8k instances, against about 68 GPU-hours for a single plain rollout pass on the same pool. Budget curation as roughly three rollout passes.
- Graph size: 33,106 nodes across the 1.8k instances, median 18 per instance, dominated by static and dynamic contextual facts rather than milestones.
- Curated trajectories exceed a 32k context; the paper extended the student to 131,072 tokens via YaRN at factor 4 for both training and inference, with tensor, context and sequence parallelism.
- All work — curation, SFT and benchmark evaluation — ran on a single 8x H200 node with vLLM serving both teacher rollouts and student inference.
- Schema-validate the proposer and critic JSON and re-prompt on violation before dropping a round. Unlocker action strings must be copy-pasteable; the critic rejects abbreviated ones on sight.

## Evidence from the paper
- Outcome filtering leaves measurable waste on the SWE-Gym pool: a single-digit percentage of retained trajectories exhaust the 100-iteration budget and pass tests without finishing normally, a comparable share of file-viewing actions revisit already-seen content, and roughly 65–70% of instances contribute no supervision at all because the teacher never produces a passing patch.
- Curating 1.8k instances beat both outcome-filtered SFT and a tool-error-masking variant on both axes simultaneously — higher resolve rate and lower per-instance inference cost — across two students, two teachers and two benchmarks. A size-matched subsample already beat both baselines on both axes, separating per-trajectory quality from data scale; the remaining margin came from instances a blinded teacher rollout would have failed, and arrived with a cost reduction rather than a verbosity increase.
- A compute-matched control granted the rejection-sampling baseline about 20% more GPU-hours as extra rollout passes; it did not close the gap, because extra passes only recover instances the teacher happens to solve at least once and never improve the trajectories already retained.
- Curated trajectories were shorter and less redundant than their outcome-filtered counterparts on the same instances, with the heavy tail of budget-exhausting rollouts largely gone, and the trained student's own rollouts inherited both properties.
- Progressive disclosure of the process graph to a blinded solver lifted its resolve rate to near-total, evidence that the graph encodes substantive prerequisites rather than post-hoc narration of the patch.

## Source paper
- **Title**: From Patches to Trajectories: Privileged Process Supervision for Software-Engineering Agents
- **Year**: 2026
- **Venue**: arXiv preprint (cs.SE)
- **Paper ID**: arxiv-2605.21996v1
- **URL**: https://arxiv.org/abs/2605.21996v1
- **arXiv ID**: 2605.21996v1
