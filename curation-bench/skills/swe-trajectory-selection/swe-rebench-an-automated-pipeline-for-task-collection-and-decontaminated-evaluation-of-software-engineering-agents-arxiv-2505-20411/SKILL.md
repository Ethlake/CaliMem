# SWE-rebench: An Automated Pipeline for Task Collection and Decontaminated Evaluation of Software Engineering Agents

## One-line decision
Use this skill to decide whether a SWE task instance is contaminated, degenerate, or wrongly tested, using provenance dates plus execution and learned quality labels. Avoid it when your rows carry no issue or PR creation date, because the contamination check compares dates and has no content-overlap component to fall back on.

## Skill metadata
- **Skill type**: task-provenance-decontamination-and-quality-filtering
- **Paper kind**: operational-method
- **Actionability**: medium
- **Evidence quality**: full_paper

## Goal
Establish, without human curation, that a task instance builds, that its tests actually discriminate the fix, that its issue text specifies the problem, and that the model you are about to train or evaluate could not have seen it.

## Problem signature
- Modality: repository-level issue-resolution instances — issue text, solution patch, test patch, executable environment — and the agent rollouts collected in them.
- Data state: rows mined from GitHub pull requests; unverified, with no human quality annotations.
- Scale regime: hundreds of thousands of PR candidates down to tens of thousands of validated tasks (paper: about 450K candidates yielding 21,336 tasks across 3,468 repositories).
- Model requirement: containers able to build and test each historical commit, plus a fine-tuned instruction model for the quality labels.

## Use when
- Your rows carry the creation date of the issue or its pull request. That column is the entire decontamination mechanism.
- You inherited a pool and need to audit it. Most of the filtering here is checkable from PR metadata and the diff alone.
- Your reward signal comes from the instance's own test patch, so a wrong test patch mislabels every trajectory on that instance.
- You need difficulty control finer than a file count, and can accept learned labels in its place.

## Do not use when
- You need content-level contamination detection. The method compares dates, never text; memorization reached by any other route is invisible to it.
- Your rows have no date and no way to recover one. Missing provenance is unknown, not clean.
- Your instances are not Python. The pipeline is language-agnostic in design but the released implementation is not.

## Required inputs
- **task_rows**: instance id, repository, issue text, solution patch, test patch.
- **issue_creation_date**: the date the issue and its PR were opened.
- **model_release_date**: the cutoff for whichever model you are training or evaluating.
- **executable_environment**: container able to install the repository at the base commit and run tests — needed only for the validation stage.

## Optional inputs
- **pre_patch_test_logs**: run with full traceback, so signature-guessing instances are visible.
- **quality_labeler**: an instruction model fine-tuned on a hand-verified benchmark's annotations.

## Outputs
- **validity_flag**: whether the instance satisfies the fail-to-pass and pass-to-pass conditions.
- **quality_labels**: issue clarity, task complexity, test patch correctness.
- **contamination_flag**: computed per row and per model, not per row alone.

## Assumptions and prerequisites
- An instance whose issue predates a model's release may be in that model's training data; only the fresh side of the comparison is a real guarantee.
- The test patch is the reward function, so an incorrect test patch produces false negatives that punish correct agents.
- A task must be solvable from its issue text alone; an underspecified issue makes a failure the task's fault, not the agent's.
- Number of files changed correlates with difficulty but is too coarse to select on.

## Procedure
1. **Filter at the pull-request level before anything expensive**
   Action: Keep instances where the issue is marked resolved, the PR is merged into the main branch, the PR is linked to exactly one issue, the issue description exceeds 10 characters, the PR both adds or modifies tests and changes non-test files, and between 1 and 15 files are affected. Split the diff into a solution patch (non-test files) and a test patch (test files only).
   Why: Without test changes there is nothing to verify against, and a PR resolving several issues does not match any one problem statement.
   Note: This is the stage a reader with an existing pool can run today — every condition is checkable from PR metadata and the diff, with no container involved. In the paper's funnel it removed roughly two-thirds of candidates.
2. **Regenerate patches from the branch head, not the merge commit**
   Action: Diff the last commit on the PR branch against the base commit. Fall back to the merge commit only when the branch has been deleted, and record which was used.
   Why: Merges into main during the PR's lifetime pull unrelated changes into a base-to-merge diff, including tests for functionality the PR never touched.
   Note: This is a correction to the original SWE-bench construction, and it is retroactive — if your rows were built from base-to-merge diffs, some carry foreign tests. The recorded commit type is the field that tells you which rows are affected.
3. **Group by version so one environment serves many instances**
   Action: Normalize git tags to major.minor, group instances by version, and anchor each group on the base commit of its most recent PR. Have an LLM read README, Dockerfile, setup.py and similar to emit up to three candidate install recipes as structured JSON, refining from error logs when a build or test run fails.
   Why: Dependency compatibility holds within a minor version, so per-instance builds are mostly wasted work.
   Note: Tags supplied a version for about 95% of instances; the remainder get their own environment. This stage is the bottleneck — a working recipe was found for at least one task in 31% of repositories — so plan for a low pass rate rather than a near-total one, and prefer the recipe-and-retry loop over an interactive install agent, which occasionally did better but cost far more.
4. **Validate the instance in both directions**
   Action: In the container, run the test patch's tests before and after applying the solution patch. Require at least one test failing before, every one of those tests passing after, and every test that already passed still passing after.
   Why: The first condition proves the bug is reachable, the second that the patch fixes it, the third that it does not break the repository.
   Note: Run with full traceback rather than suppressed output. AttributeError and ImportError in the pre-patch log mean the tests demand a signature that does not exist yet, so the agent has to guess it — and reduced traceback verbosity hides exactly those cases, leaving the instance looking valid. Record the finding as metadata rather than dropping the row, since some instances are legitimately about fixing an import.
5. **Pin the environment on first success**
   Action: Capture exact dependency versions after the first successful setup and reuse them for every rebuild of that instance or version group.
   Why: Python projects rarely pin their dependencies, so an instance that validated once quietly stops reproducing as its transitive dependencies move.
   Note: Pin at the group level, matching how the environment was resolved, or you re-solve the same dependency set once per instance.
6. **Label the quality that execution cannot see**
   Action: Fine-tune an instruction model on the human annotations of a hand-verified SWE benchmark to predict three independent binary labels from the issue text, solution patch and test patch: issue clarity, task complexity, and test patch correctness.
   Why: An instance can build, validate, and still be unsolvable from its issue text or judged by tests that key on implementation details rather than behavior.
   Note: The fine-tuning is what makes this work — the same base model prompted directly was substantially weaker on complexity, 68% against 81% accuracy. Do not treat the three labels as equally reliable: complexity reached about 81%, issue clarity 79%, and test patch correctness only 67%, and test patch correctness is the one deciding whether your reward signal is honest.
7. **Flag contamination per row and per model, by date**
   Action: Record the creation date of the issue and its PR. Mark an evaluation as potentially contaminated whenever the instance's date precedes the release date of the model under test.
   Why: A public benchmark that predates a model cannot separate generalization from memorization, and the only evidence available without training-set access is chronology.
   Note: The flag is a property of a (row, model) pair, so it has to be recomputed whenever the model changes — the same instance is clean for one model and suspect for another. Nothing in this method inspects text overlap, so a leak by any other route is undetected.

## Parameters to set
- **pr_filter_thresholds** — Role: which pull requests become candidate instances. How to set: apply the single-linked-issue, tests-plus-code, and file-count conditions from step 1. Default/range: 1 to 15 files, issue text longer than 10 characters. Effect: loosening admits instances whose issue text does not describe the patch; tightening cuts yield at the cheapest point in the pipeline.
- **structural_caps** — Role: how large a task may be before it is set aside. How to set: cap the solution patch and the problem statement, and cap the number of fail-to-pass tests. Default/range: the paper's benchmark subset used at most 3 modified files, a solution patch under 500 words, a problem statement of 16 to 1,000 words, and at most 50 fail-to-pass tests. Effect: these define what "degenerate" means operationally — a one-word issue and a 200-file patch both fail here without any model call.
- **quality_label_cutoffs** — Role: which learned label values you keep. How to set: choose per label, weighting them by their measured accuracy. Default/range: the paper's benchmark subset required a difficulty label below 3 on a scale where lower means easier. Effect: the difficulty cutoff controls how much of the pool is solvable at all; the test-correctness cutoff controls how much of it is honestly scored, and it is the noisier of the two.
- **recency_window** — Role: the date after which a row counts as uncontaminated. How to set: take the release date of the newest model you will train or evaluate. Default/range: the paper's benchmark required issues created in 2025. Effect: moving the window forward shrinks the usable pool quickly, which is why the pipeline is built to keep collecting.

## Validation checks
- Recompute contamination flags whenever the model changes; a row cleared for a previous model is not cleared for a newer one.
- Confirm every kept row has a creation date at all. A missing date is unknown provenance, not clean provenance.
- Inspect pre-patch test logs for AttributeError and ImportError, and confirm they were captured with full traceback rather than suppressed.
- Evaluate more than once. The paper ran every model five times over its 294-task benchmark and reported the standard error and pass@5 alongside the mean; it names reporting a best-of-N run as pass@1 as a specific malpractice.
- Do not lean on file count as your difficulty control. It tracks difficulty only coarsely — one model's resolve rate fell from roughly 29% at one changed file to roughly 18% at three or more.

## Failure modes
- Date-based decontamination proves nothing about a row whose date is after the model release but whose content circulated earlier, and it over-flags rows a model never saw. It is a marker, not a verdict.
- The learned quality labels contain real error, and the weakest of the three is the one about test correctness — precisely the label that certifies your reward signal.
- Install recipes are LLM-generated and their prompting was tuned on a small set of repositories, so unusual build systems fail in ways the pipeline records as an install failure rather than as a defect.
- Fully automated collection leaves some tasks imperfectly described or unsolvable from the issue alone, which lowers absolute resolve rates relative to hand-verified benchmarks. Scores are not comparable across the two.

## Adaptation notes for SWE trajectory selection
- If you cannot collect tasks, read this as a checklist over columns you already hold rather than a pipeline to run. Most of it is metadata arithmetic.
- The decontamination check needs exactly one column and no infrastructure: issue or PR creation date against your model's release date. Repository name does not substitute — a fresh issue in a famous repository is fine, and an old issue in an obscure one is not.
- Degeneracy checks that run with no environment at all: single linked issue, PR touching both tests and code, file count in range, solution patch under a word cap, problem statement long enough to specify something and short enough to be one task, English text, and clean pre-patch logs where you have them.
- Checks that genuinely need containers: the fail-to-pass and pass-to-pass conditions. Without them you inherit whatever your source dataset validated, so read its stated criteria and treat anything unstated as unmet.
- Filtering trajectories cannot repair a degenerate task. If the test patch is wrong, every rollout on that instance is mislabeled and an outcome-filtered pool inherits the defect as a label error — so audit tasks before you filter trajectories, not after.
- The three quality labels ship as metadata on the released dataset. Reproducing them on your own rows means fine-tuning on a hand-verified benchmark's human annotations; zero-shot prompting the same base model was materially worse.

## Implementation notes
- Order the stages by cost: PR-level filters, then version grouping so one build serves a group, then containers, then labeling. The paper's funnel narrows from roughly 450K candidates to about 150K after filtering to about 21K validated, with installation and validation accepting around 14%.
- Generating several candidate install recipes and refining them from error logs was chosen over an interactive install agent purely on cost; the agent was better in some cases and far more resource-hungry in all.
- Instances are grouped and rebuilt from pinned dependency sets, so cache at the version-group level, not the instance level.
- The paper's own leaderboard fixes the scaffold, the prompt, and a 128K context across models, and disables function calling, so that scaffolding differences do not confound the comparison.

## Evidence from the paper
- The pipeline produced 21,336 validated instances across 3,468 repositories with no manual curation, at each stage rejecting far more than it kept.
- The fine-tuned quality labeler beat the same base model prompted directly, and its three labels differ enough in accuracy that they should not be thresholded identically.
- Two releases of the same open model scored alike on the freshly collected benchmark but diverged on the older static one, which the paper reads as a sign of contamination in the older benchmark rather than a real capability gap.
- One frontier model's resolve rate fell noticeably from an earlier task slice to a later one, which is the pattern a temporally sliced benchmark exists to expose.
- Repeated runs over the same task set showed enough variance that single-run numbers are unrepresentative, which is why the design mandates several runs and reports dispersion.

## Source paper
- **Title**: SWE-rebench: An Automated Pipeline for Task Collection and Decontaminated Evaluation of Software Engineering Agents
- **Year**: 2025
- **Venue**: NeurIPS 2025
- **Paper ID**: arxiv-2505.20411v2
- **URL**: https://arxiv.org/abs/2505.20411
- **arXiv ID**: 2505.20411v2
