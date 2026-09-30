# SWE-smith: Scaling Data for Software Engineering Agents

## One-line decision
Use this skill when rollouts carry an execution-verified pass/fail label and you need the curation rule that turns them into an SFT set — keep resolved runs, cap repeats per task, spread across repositories and bug-generation strategies. Avoid it when no test-based outcome exists per row, because every filter here sits downstream of that label.

## Skill metadata
- **Skill type**: trajectory-pool-curation
- **Paper kind**: operational-method
- **Actionability**: high
- **Evidence quality**: full_paper

## Goal
Synthesise executable software-engineering task instances from ordinary Python repositories, roll a strong expert agent over them, and curate the successful rollouts into a few thousand trajectories that fine-tune a small code LM into an issue-resolving agent.

## Problem signature
- Modality: multi-turn agent chat logs whose assistant turns emit bash and file-edit tool calls.
- Data state: task instances with per-repository containers; each rollout labelled by unit tests.
- Scale regime: tens of thousands of task instances; thousands of retained trajectories.
- Model requirement: an expert LM to roll out, a code LM to fine-tune, containers to run tests.

## Use when
- You need training tasks for repositories that have no usable issue/PR history.
- You hold a pool of rollouts and need a defensible rule for which ones to train on.
- You want repository and task-type coverage to be an explicit knob rather than an accident of sampling.

## Do not use when
- No execution environment exists, so "resolved" cannot be established by running tests.
- The target language falls outside what your harness can install and test.
- The trajectories were produced in a scaffold whose action format differs from the one you will infer in and you cannot convert them.

## Required inputs
- **repositories**: installable codebases whose existing test suite mostly passes.
- **bug_synthesis**: procedures that break tests — LM rewrite of a function, AST mutation, reverting a merged PR, or combining patches.
- **expert_model**: a strong LM driven by an agent scaffold to attempt each task.
- **test_harness**: a runner that decides Fail-to-Pass, and therefore resolved.

## Optional inputs
- **issue_generator**: an LM that writes GitHub-issue-style problem statements from the bug patch and a failing test.
- **difficulty_rater**: a model that scores tasks easy / medium / hard.

## Outputs
- **task_instances**: bug patches paired with their Fail-to-Pass tests and a problem statement.
- **trajectory_pool**: recorded expert rollouts, each labelled resolved or not.
- **sft_set**: the resolved, per-instance-capped subset actually used for fine-tuning.

## Assumptions and prerequisites
- Breaking an existing passing test is an acceptable proxy for a real bug.
- All tasks from one repository can share one container image, so storage scales with repositories, not tasks.
- A resolved rollout is worth imitating even though the bug it fixes was synthetic.
- The expert's tool-call format can be rewritten into the format the student will emit.

## Procedure
1. **Build one execution environment per repository**
   Action: Install each repository at its latest commit in a container, run the suite, and keep the image only if the suite is largely green.
   Why: Every downstream filter is a test result, so a repository whose suite is already red produces no signal.
   Note: The authors required more than 80% of existing tests to pass, and drew candidates from the 5,000 most-downloaded PyPI packages with at least 1,000 GitHub stars, excluding the 12 SWE-bench test repositories. One image per repository, rather than per task, is what holds storage to hundreds of GB.
2. **Synthesise bug candidates by several strategies**
   Action: Per repository, produce candidate patches by prompting an LM to corrupt a function, prompting it to rewrite a function from its header and docstring, mutating the AST procedurally, reverting a merged PR, and combining single-function patches within a file or module.
   Why: The strategies differ in patch size, difficulty and resemblance to real fix work, so mixing them widens the training distribution.
   Note: Yields differ sharply — combining patches nearly always breaks a test, while PR reversion and LM rewrite land near a third — so budget candidates per strategy rather than uniformly.
3. **Validate candidates by execution**
   Action: Apply each patch, run the suite, and keep only patches that break at least one previously passing test; record those tests as the Fail-to-Pass set.
   Why: Execution converts a guess about a bug into a checkable task with a reward.
   Note: Cap test runtime — the authors used two minutes — and discard candidates that exceed it, or a handful of pathological patches will dominate validation cost.
4. **Write problem statements with an LM**
   Action: Give an LM the bug patch, the source of one random Fail-to-Pass test, and the failing test output, and ask for issue-style text containing reproduction code.
   Why: Issue text sets how hard localisation is, and the agent needs something to read.
   Note: Do not paste the Fail-to-Pass test into the statement. Leaking the check produced more successful expert rollouts but trained a student that stopped writing reproduction scripts, and resolve rate fell.
5. **Roll out the expert and record every attempt**
   Action: Run the agent scaffold with a strong expert model over a subset of task instances under fixed step and cost caps, saving each trajectory with its resolved label.
   Why: Rejection sampling needs the failures on record as well as the successes, and the caps make cost predictable.
   Note: The authors capped runs at 75 steps and $2.00; the step ceiling is what usually binds. Attempt instances more than once — repeated attempts are what create the duplicates step 6 exists to manage.
6. **Filter to resolved, then cap repeats per task instance**
   Action: Drop unresolved rollouts, then keep at most a fixed number of trajectories per task instance.
   Why: Instances the expert solves on every attempt are the easy tail; admitting them unbounded skews the set toward tasks the student already handles.
   Note: The cap was 3, and it is the only trimming applied after the resolved filter. It removed roughly a fifth of the successful pool.
7. **Convert response format, then fine-tune**
   Action: Rewrite the expert's function-calling turns into the response format the student will produce at inference, then fine-tune on the converted trajectories.
   Why: A student trained on a format it cannot emit learns nothing it can use.
   Note: The paper states plainly that fine-tuning directly on the raw expert trajectories does not work. This conversion is load-bearing, not cosmetic.

## Parameters to set
- **per_instance_cap** — Role: Maximum trajectories retained for one task instance. How to set: Fix a small integer and apply it after the resolved filter. Default/range: 3; 1-3. Effect: Lower caps shrink the set and raise task diversity; higher caps readmit easy-task duplicates.
- **strategy_mix** — Role: Share of the set drawn from each bug-generation strategy. How to set: Weight by measured downstream value, not by how many candidates a strategy yields. Default/range: PR-reversion, LM-rewrite and procedural roughly balanced; near-zero for LM-modify. Effect: At a matched trajectory count the weakest strategy trailed the best by about 3.5 points of student resolve rate.
- **repository_spread** — Role: Number of distinct repositories represented. How to set: Widen across repositories before deepening any one. Default/range: 100+; the released set spans 123 repositories with 10 or more trajectories from 91 of them. Effect: At fixed trajectory count, performance rose roughly logarithmically with repository count.
- **step_and_cost_caps** — Role: Termination limits on expert rollouts. How to set: Set a step ceiling and a spend ceiling and expect the step ceiling to bind. Default/range: 75 steps, $2.00. Effect: Tighter caps truncate long solves and bias the pool toward short ones.

## Validation checks
- Resolved-only selection beats an unfiltered random sample of equal size; the paper checked this across sizes from 100 to 1600.
- No task instance appears more times than the cap allows.
- Trajectory length has not collapsed: the retained set averaged 58 turns, about 29 agent actions.
- The repository histogram has no single project dominating the head.

## Failure modes
- Easy-data bias: instances solved on every attempt flood the set unless capped.
- A problem statement that leaks the evaluation check trains the student to skip reproduction.
- Format mismatch between expert tool calls and student output silently wastes the whole run.
- Homogeneous sourcing narrows the action distribution; templated issue text cut unique actions by about a third relative to LM-written text.
- Selecting by rated difficulty does not help: four equal-size SFT sets built at ascending difficulty landed within about 3 points of each other with no ordering.

## Adaptation notes for SWE trajectory selection
- The resolved flag is the paper's primary filter and the only one validated against random selection. Apply it first; treat everything after it as trimming.
- The task-instance identifier is the grouping key for the cap. Group by it, keep at most three rows per group, and prefer breadth over depth when the budget binds.
- Repository identity is usually recoverable from the instance identifier; use it to spread the subset instead of letting one large project dominate.
- For pools derived from this pipeline the bug-generation strategy is also encoded in the instance identifier, so a reader can reweight toward PR-reversion and rewrite tasks offline without rerunning anything.
- The generating-model column separates expert sources. The released set is overwhelmingly from one strong expert; mixing in weaker experts changes demonstration quality, not merely row count.
- Do not build a difficulty score and select on it. The paper measured that axis directly and found it flat.

## Implementation notes
- Cost is dominated by rollouts, not synthesis: bug and issue generation across the full 50k-instance dataset ran about $1,360, while expert rollouts cost dollars and minutes per attempt.
- Selection itself is a group-by over provenance columns and is effectively free; run it deterministically so subsets are reproducible.
- Trajectories are long — 58 turns on average — so context length and truncation, not disk, are the practical constraints on the fine-tuning step.
- Sharing one image per repository held the environment set near 295 GB, against an estimated 50-150 TB for per-instance images at the same task count.

## Evidence from the paper
- The pipeline produced about 50k execution-validated task instances across 128 repositories, with roughly half of all generated candidates surviving the break-a-test filter.
- Expert rollouts were attempted on 8,686 unique instances over 17,906 attempts; 36% of attempts resolved, giving 6,457 successful trajectories, which the per-instance cap of 3 trimmed to the 5,016 used for training.
- Fine-tuning only on resolved trajectories beat randomly sampling unfiltered trajectories across sizes from 100 to 1600, which makes the resolved filter the load-bearing selection rule rather than an assumption.
- At a matched 507 trajectories per arm, the bug-generation strategy behind a task changed downstream resolve rate substantially, with PR reversion best and LM-modify clearly worst; strategy is a real selection axis.
- Rated task difficulty was not a useful axis: equal-size sets at four difficulty levels produced student resolve rates within a few points of each other with no monotone trend, even though expert solve rates fell steeply with difficulty.
- Holding trajectory count at 700, drawing them from more repositories improved performance approximately logarithmically in repository count.
- LM-written issue text trained students about as well as the repositories' original human-written issue text; supplying the failing test instead was worse despite producing more successful rollouts.

## Source paper
- **Title**: SWE-smith: Scaling Data for Software Engineering Agents
- **Year**: 2025
- **Venue**: arXiv preprint
- **Paper ID**: arxiv-2504.21798v2
- **URL**: http://arxiv.org/abs/2504.21798
- **arXiv ID**: 2504.21798v2
