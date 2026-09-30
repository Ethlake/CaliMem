# Skywork-SWE: Unveiling Data Scaling Laws for Software Engineering in LLMs

## One-line decision
Use this skill when you need a second, larger-scale reading on whether adding software-engineering trajectories keeps paying off, together with the funnel of hard filters that produced them. Avoid it when you want a ranking signal among already-valid trajectories, because this pipeline filters on validity and format only and never scores one success above another.

## Skill metadata
- **Skill type**: trajectory-pool-construction-and-scaling
- **Paper kind**: operational-method
- **Actionability**: medium
- **Evidence quality**: full_paper

## Goal
Build a large, execution-validated pool of real GitHub issue-fix tasks by automated funnel filtering, roll several strong models over them, keep only fully test-passing trajectories, and measure how resolve rate grows with the number of trajectories trained on.

## Problem signature
- Modality: multi-turn agent trajectories from a bash-and-editor scaffold, often exceeding 50 rounds.
- Data state: real merged pull requests converted into instances, each with its own container and unit tests.
- Scale regime: tens of thousands of candidate instances; roughly ten thousand validated; thousands of successful trajectories.
- Model requirement: a code LM to fine-tune; several strong proprietary models to generate rollouts.

## Use when
- You are choosing a target subset size and want evidence about where returns start to bend.
- You are building a pool from raw GitHub data and need the order in which filters should be applied.
- You need repository breadth rather than depth, drawn from thousands of projects instead of a dozen.

## Do not use when
- You need to rank or prune among trajectories that are already valid; this method admits all of them.
- Your evaluation set shares repositories with your training pool, which this paper explicitly warns inflates results.

## Required inputs
- **repository_metadata**: GitHub repositories with owner/name and star counts, filtered for completeness.
- **pull_requests**: merged PRs that close a linked issue and modify test files.
- **install_and_test_config**: a default per-instance command set — Python version, dependency install, pre-install packages, test command.
- **rollout_models**: strong LMs run through an agent scaffold to attempt each instance.

## Optional inputs
- **critic_model**: a scorer for selecting among multiple rollouts, used only at inference time.

## Outputs
- **validated_instances**: task instances with a non-empty FAIL_TO_PASS set and a runnable image.
- **trajectory_pool**: rollouts whose final patch passed every test.
- **sft_set**: the format-consistent subset actually trained on.

## Assumptions and prerequisites
- A merged PR that closes an issue and touches test files is a candidate task; everything else is discarded early.
- A single default install-and-test configuration is acceptable, at the cost of losing instances it cannot handle.
- A trajectory counts as valid only if its final patch passes the whole suite, not merely the previously failing tests.
- Trajectories longer than about 50 rounds may exceed a 32k training context, which bounds what is trainable.

## Procedure
1. **Collect and pre-filter repository metadata**
   Action: Scrape repository metadata through the GitHub API, drop entries missing required fields, prioritise higher star counts, and exclude every repository present in your evaluation benchmark.
   Why: Repository-level exclusion is the only reliable guard against leakage, and it must happen before any expensive step.
   Note: This filter is brutal by design — about 151k scraped repositories reduced to roughly 8.5k with complete metadata. The paper separately warns that training and testing on PRs from the same repository inflates performance even without literal overlap.
2. **Convert pull requests into candidate instances**
   Action: Keep only merged PRs that close a linked issue via keywords and that modify a test file, recording base commit, gold patch and test patch.
   Why: The test patch is what makes the instance checkable; a PR without one cannot be validated.
   Note: Roughly 147k candidate instances came out of this stage, so expect the raw candidate count to be an order of magnitude above what survives.
3. **Filter by installability before building images**
   Action: Check out each base commit in a base environment, run the default install commands, and discard instances that fail to install.
   Why: Installation is far cheaper than a full per-instance image build plus test run, so it belongs before them.
   Note: This was the single largest cut in the funnel — about 123k of 147k candidates were dropped here, leaving roughly 23k.
4. **Validate by execution and keep FAIL_TO_PASS instances**
   Action: Run the suite with the test patch alone, then with the test patch plus the gold patch, and retain only instances with a non-empty set of tests that flip from failing to passing.
   Why: That flip is the definition of a resolvable task and the reward the rollouts will be graded against.
   Note: About 13k of the 23k installable candidates still failed here, leaving roughly 10k validated instances across about 2.5k repositories. Build images in mini-batches and delete them after validation, or disk becomes the binding constraint.
5. **Roll out several strong models**
   Action: Generate trajectories for each instance with multiple strong proprietary models through the agent scaffold, capped at a fixed number of rollout turns.
   Why: Different models solve different instances, so mixing them widens coverage of the instance pool.
   Note: The turn cap was 100. Data collection efficiency is low — per-model resolve rates on this pool topped out near 20% and fell into low single digits for weaker models, so plan for the majority of rollouts to be discarded.
6. **Validate trajectories on the full suite**
   Action: Apply each trajectory's final patch and rerun the repository's test suite; keep the trajectory only if every test passes.
   Why: A patch that fixes the target tests while breaking others is not a demonstration worth imitating.
   Note: This is stricter than requiring only the FAIL_TO_PASS tests to flip, and it is the only quality filter applied to trajectories.
7. **Filter for format consistency and fine-tune**
   Action: Drop trajectories that do not conform to the training format, then supervised-fine-tune the code LM on the remainder.
   Why: Multi-turn agent logs vary in tool-call shape across generating models, and inconsistent rows corrupt the target distribution.
   Note: This removed only a small residue — about 8.4k successes became 8.2k trained rows — so treat it as hygiene, not selection.
8. **Read the scaling curve**
   Action: Fine-tune at several trajectory counts and plot resolve rate against the count on a log axis.
   Why: The shape tells you whether the next tranche of trajectories is worth collecting.
   Note: The relation was log-linear, so each equal increment of resolve rate costs a further multiplication of the data. Read "no saturation" as "still rising", not as "linear returns".

## Parameters to set
- **star_and_metadata_threshold** — Role: Which repositories enter the funnel. How to set: Require complete metadata and prioritise star count. Default/range: complete-metadata only, star-ranked. Effect: Raising it buys quality and loses long-tail repository diversity.
- **default_test_config** — Role: The single install and test command set applied to every instance. How to set: Choose a broadly applicable Python version, dependency source and test runner. Default/range: one config for the whole corpus. Effect: A narrow config loses most candidates at the install stage; a broad one raises per-instance validation cost.
- **max_rollout_turns** — Role: Cap on agent interaction rounds during generation. How to set: Set high enough that hard instances are reachable. Default/range: 100. Effect: Resolve rate rose from about 28% at 10 turns to 38% at 100, with most of the gain before 25 turns.
- **trajectory_budget** — Role: How many successful trajectories to train on. How to set: Read your own curve; expect log-linear returns. Default/range: the paper trained on 8,209. Effect: Under a log-linear law, doubling the set buys a roughly constant increment of resolve rate.

## Validation checks
- No repository in the training pool appears in the evaluation benchmark.
- Every retained instance has a non-empty FAIL_TO_PASS set.
- Every retained trajectory's final patch passes the full suite, not only the target tests.
- Trajectory token lengths fit the training context window; runs past about 50 rounds routinely exceed 32k tokens.

## Failure modes
- Repository-level leakage between training pool and benchmark, which the paper flags as inflating results even in the absence of instance overlap.
- A single default install configuration silently discarding most of the candidate pool.
- Long trajectories being truncated rather than dropped, teaching the model to stop mid-task.
- Reading a log-linear curve as an argument for unbounded collection; the per-doubling gain is constant, so cost per point grows.

## Adaptation notes for SWE trajectory selection
- This paper supplies a size argument, not a ranking rule: within the set of resolved, format-clean trajectories it makes no distinction, so it cannot tell a reader which rows to prefer.
- Its usable selection guidance is negative and structural — exclude by repository to avoid leakage, exclude by format inconsistency, exclude anything whose final patch does not pass the whole suite.
- The resolved flag in a pool built this way means "passed the entire suite", which is stricter than "flipped the target tests"; check which definition your pool used before assuming the rows are equivalent.
- Where the generating model is recorded, it is a coverage axis rather than a quality axis here: several models were mixed deliberately because each resolved a different slice of the instance pool.
- Repository breadth is available in pools built this way — thousands of projects rather than a dozen — so repository-stratified selection is meaningfully different from instance-stratified selection.

## Implementation notes
- Order the funnel by cost: metadata, then PR attributes, then installability, then full execution validation. Each stage is cheaper than the one after it and removes most of its input.
- Interleave rollout and validation in mini-batches and delete images between batches; the validated instance set here occupied about 11.9 TB.
- Cache per-trajectory token counts before training; the 32k context bound is what decides whether a long run is trainable.
- The fine-tune itself is modest next to data collection — a 32B model over roughly 8k trajectories for three epochs on eight GPUs took about twelve hours.

## Evidence from the paper
- The funnel produced roughly 10.2k execution-validated instances from about 2.5k repositories, out of about 147k PR-derived candidates — a survival rate near 7%, with installability the largest single cut.
- Rolling several strong proprietary models over the pool yielded about 8.4k successful trajectories at per-model resolve rates topping out near 20% and reaching low single digits for the weakest; format filtering left 8,209 for training.
- Resolve rate on the held-out verified benchmark rose log-linearly with the number of training trajectories, with no saturation at 8,209.
- This agrees in direction with SWE-Gym, which also reported no saturation, and extends the observation by more than an order of magnitude — SWE-Gym read its curve up to 491 trajectories, this paper up to 8,209.
- The agreement is weaker than it appears: both papers fine-tune the same base code model inside the same agent scaffold, so this is closer to a scale extension of one setting than to two independent confirmations.
- The two also differ on what the curve implies. SWE-Gym concluded that instance and repository diversity were not yet binding at its scale; this paper builds from thousands of repositories and attributes its result to volume plus diversity together, without separating the two.
- Best-of-N selection over independent rollouts at inference added a further large gain, but it requires running the agent repeatedly and is not available to a reader selecting from a fixed pool.

## Source paper
- **Title**: Skywork-SWE: Unveiling Data Scaling Laws for Software Engineering in LLMs
- **Year**: 2025
- **Venue**: arXiv technical report
- **Paper ID**: arxiv-2506.19290v1
- **URL**: http://arxiv.org/abs/2506.19290
- **arXiv ID**: 2506.19290v1
