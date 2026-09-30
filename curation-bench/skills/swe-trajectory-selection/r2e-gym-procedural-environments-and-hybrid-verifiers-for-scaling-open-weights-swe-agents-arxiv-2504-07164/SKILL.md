# R2E-Gym: Procedural Environments and Hybrid Verifiers for Scaling Open-Weights SWE Agents

## One-line decision
Use this skill when you can build executable environments from commit history and want an outcome filter for the trajectories rolled out in them. Avoid treating its hybrid verifier as a data filter: that half scores sibling candidates for one task at inference time and does not rank an arbitrary pool.

## Skill metadata
- **Skill type**: executable-task-synthesis-and-outcome-filtering
- **Paper kind**: operational-method
- **Actionability**: medium
- **Evidence quality**: full_paper

## Goal
Manufacture verifiable SWE task environments from ordinary commits rather than from human-written issues and tests, roll a teacher agent through them, and keep only the trajectories the environment's tests certify.

## Problem signature
- Modality: ReAct rollouts over a repository with a bash terminal, file editor and search tool, ending in a patch.
- Data state: raw commit history; no issues, no curated tests, no environments.
- Scale regime: thousands of executable environments (paper: 8,135, reduced to 4,578 after repository decontamination) yielding a few thousand kept trajectories.
- Model requirement: a strong teacher model for rollouts and for backtranslating issues; container infrastructure to build and run each historical commit.

## Use when
- You can build and run a repository at a historical commit. Every filter in the data half of this method is execution-based, and none of it degrades to a static heuristic.
- Your candidate commits outnumber your issue-linked commits. Backtranslation is the point of the recipe: it unlocks commits that have no human-written issue attached.
- You are producing training rows and need an outcome label. Rejection sampling against the environment's tests is the part a data-selection reader actually uses.
- You are separately doing inference-time patch selection over many rollouts for one task. Only then does the hybrid verifier apply.

## Do not use when
- You want a per-row quality score over a pool where each row is a different task. The execution-based score is defined relative to the other candidates for the same task, and the top-n gate ranks within that same candidate set; neither is meaningful outside it.
- You cannot install the project. The paper's dependency resolution is explicitly semi-manual and is named as the step that does not scale.
- Your rows are already outcome-verified. Then the data half of this method has nothing left to remove.

## Required inputs
- **commit_history**: full clones of permissively usable repositories, with per-commit diffs.
- **build_recipe**: a working install for each historical commit, inside a container.
- **existing_or_generated_tests**: tests that fail before the commit's non-test changes and pass after.
- **teacher_model**: the model rolled out to produce candidate trajectories.

## Optional inputs
- **human_issue_text**: used when present; the recipe exists because it usually is not.
- **verifier_training_pool**: correct and incorrect trajectories, needed only for the inference-time reranker.

## Outputs
- **executable_environments**: task instances with a problem statement, a build, and a fail-to-pass test set.
- **verified_trajectories**: the rollouts whose final patch passed the environment's tests.
- **verifier_scores**: per-candidate execution-based and execution-free scores — inference-time artifacts, not row labels.

## Assumptions and prerequisites
- A commit whose non-test changes flip a failing test to passing is a usable bug-fix task, whether or not anyone filed an issue about it.
- A backtranslated problem statement is only as good as the evidence in its prompt; the failing test output is what keeps it specific.
- Generated tests are written with the gold patch in context, so they certify the environment, not an unseen candidate patch.
- Repository overlap, not instance overlap, is the contamination unit the paper controls for.

## Procedure
1. **Filter commits to small, test-correlated changes**
   Action: Keep commits with at most 5 non-test files modified, at most 100 edited lines across them, a patch under 2,000 characters, no more than 1 deleted entity, at most 3 added and 3 edited entities, and no more than 10 statement-level changes. Apply an LLM judge on top.
   Why: Large or documentation-only commits do not become solvable single-issue tasks, and filtering them before the expensive build step is the main cost control.
   Note: The thresholds are applied at both line and AST-entity level, so a small line diff spread across many functions is still rejected. These caps also decide the difficulty of everything downstream — the resulting tasks are small-scope by construction.
2. **Build the historical commit and validate the tests**
   Action: Extract dependencies, generate several candidate configurations, and try each until one builds. Then identify fail-to-pass tests: failing at the buggy commit, passing after the fix.
   Why: Without a working build there is no verification signal at all, and without fail-to-pass tests there is no way to score a candidate patch.
   Note: The paper calls this step semi-manual and the hardest to scale. Where a commit ships no usable tests, generate fail-to-pass tests instead — but generate them with the ground-truth patch in context, which is what makes them reliable and also what disqualifies them as a blind judge.
3. **Backtranslate the problem statement from the commit and the test output**
   Action: Prompt a model with the commit message, the non-test diff, the test-file changes, the old failing and new passing executions, the failing test functions and the extracted assertion failures. Ask for an issue that describes the bug without revealing the fix.
   Why: Backtranslating the diff alone yields generic statements that do not identify the bug; execution evidence is what makes the statement directed.
   Note: Withholding the solution is a prompt constraint, not an enforced property — audit a sample for statements that hand over the fix, since a leaked solution turns the whole downstream trajectory into a copy exercise.
4. **Decontaminate at the repository level**
   Action: Drop every environment whose repository appears in the benchmark you intend to evaluate on.
   Why: Instance-level deduplication does not prevent a model from learning a benchmark repository's idioms and test layout.
   Note: This is expensive — the paper's pool fell from 8,135 to 4,578 environments — and it is the step most often skipped. Do it before rollout collection, not after, or you pay for trajectories you must then discard.
5. **Roll out and reject on tests**
   Action: Run the teacher agent under a ReAct scaffold with a file editor, a search tool, bash execution and a submit tool, then keep only trajectories whose final patch passes the environment's tests.
   Why: This is the training-data filter. Everything a data-selection reader can take from this paper ends here.
   Note: Cap the rollout — the paper used at most 40 steps, 32K tokens per trajectory, a 10-minute trajectory timeout and 90 seconds per action, collecting at temperature 0.2. The step and time caps are not cosmetic: without them an agent that launches a long-running process consumes the budget. Yield is low, so plan for it: about 3,300 kept trajectories came from 2,048 distinct environments out of 4,578.
6. **Train on thoughts as well as actions**
   Action: Make both the agent's reasoning and its tool calls SFT targets.
   Why: Dropping the thoughts cost several points of resolve rate in the paper's ablation, on the same data.
   Note: This constrains collection, not just training — if your logging discards reasoning text, the row is already degraded before selection begins.
7. **Only for inference-time reranking: score candidates two ways and combine**
   Action: Build an execution-based score — a trained testing agent writes a script of M=10 diverse tests, the score is the count of those tests a candidate passes, zeroed unless the candidate ties the best regression-test score among the candidates. Build an execution-free score by fine-tuning a model to emit YES or NO for a trajectory-plus-patch and taking P(YES)/(P(YES)+P(NO)). Combine as execution-free-restricted-to-top-n plus execution-based.
   Why: The two signals fail differently — tests give direct evidence but rarely separate candidates, while the learned scorer separates everything but is judging style.
   Note: Read the shape of the combination before borrowing it. The execution-based term depends on the maximum regression score across the candidate set and the top-n gate is a rank within that set, so both are relative to sibling candidates for one task. There is no absolute per-row score here. The paper does not report the value of n.

## Parameters to set
- **commit_scope_caps** — Role: decides which commits become tasks. How to set: apply the file, line, character and entity caps above at line and AST level. Default/range: the paper's seven thresholds. Effect: tightening raises task cleanliness and cuts yield; loosening admits sprawling commits whose fail-to-pass tests no longer isolate one behavior.
- **rollout_caps** — Role: bounds a trajectory's length and runtime. How to set: step limit, token limit, per-action timeout, whole-trajectory timeout. Default/range: 40 steps, 32K tokens, 90s per action, 10 minutes overall. Effect: mainly a cost and hygiene control; a trajectory that hits the cap is truncated, not failed, so check whether truncated rows survive your outcome filter.
- **tests_per_script (M)** — Role: how many generated tests a testing-agent rollout writes. How to set: fixed in the prompt. Default/range: 10. Effect: more tests raise the chance that at least one discriminates, at proportional execution cost. Inference-time only.
- **top_n** — Role: how many execution-free-ranked candidates the execution score is allowed to act on. How to set: swept in the paper but the chosen value is not reported. Default/range: not recoverable. Effect: restricting to higher-ranked candidates limits the damage a toxic test can do; the paper measured a gain from switching it on. Inference-time only.

## Validation checks
- Measure the yield at each stage — commits kept, builds that succeed, environments with valid fail-to-pass tests, rollouts that pass. A stage with near-total acceptance is usually not running.
- Diff the repository list of your kept environments against your evaluation benchmark's repositories, and check it again after any pool refresh.
- On a sample of backtranslated statements, check that the fix is not stated. This is the failure mode that silently inflates downstream resolve rates.
- Before trusting generated tests as a judge, measure their distinguishability — what fraction behave differently on correct and incorrect patches (under 20% for most of the paper's problems) — and their toxicity, the fraction that pass an incorrect patch and fail a correct one (rare overall, near 10% on a minority of problems).
- Plot resolve rate against trajectory count before buying more rollouts; the paper's smaller model saturated near 800 trajectories while the larger one was still improving at 3,200.

## Failure modes
- Treating the hybrid verifier as a pool filter. Its execution term is zeroed for any candidate not tied for the best regression score in its own candidate set, so applied one row at a time it collapses.
- Trusting the execution-free verifier's absolute score. It is the only piece with a per-row meaning, but the paper showed it leans on the trajectory rather than the patch — removing the trajectory from its input dropped Best@26 from 42.8% to 37.6%, and an attention analysis found it fixating on confident-sounding agent summaries.
- Relying on regression tests alone. They improved candidate selection but left a gap that only generated reproduction tests closed.
- Using zero-shot reproduction tests in place of a trained testing agent. The paper compared both inside the same framework and the trained agent, which inspects existing tests and gets execution feedback, ranked better.

## Adaptation notes for SWE trajectory selection
- The transferable filter is narrow and strong: run the candidate patch against the instance's fail-to-pass and pass-to-pass tests and keep the trajectory only if it passes. Everything else in the data half exists to manufacture the environment that makes that filter possible.
- If you already hold rows with an outcome column, steps 1 through 4 are not yours to run; use them instead as an audit of how your pool was built — were commit scopes capped, were repositories decontaminated, were the tests validated in both directions.
- Repository-level decontamination is the reusable idea for an existing pool. It needs one column, the repository name, and it is checkable without any environment.
- The execution-free verifier is the only component that yields a standalone score for a single trajectory, which makes it tempting as a pool ranker. The paper's own analysis is the reason to be careful: it was trained on balanced correct and incorrect trajectories to predict outcome, and it learned to read the agent's self-assessment.
- Two collection-side findings change what you keep rather than how you filter: reasoning text must be preserved as a training target, and synthetic backtranslated problem statements trained as well as real GitHub issues at a matched trajectory count — so a row is not worth less for having a generated issue.

## Implementation notes
- Order the pipeline so the cheap filters precede the container build; the build and the rollouts are where the money goes.
- Cache the frozen dependency set for each environment after its first successful build, and reuse it for every rebuild.
- The paper's SFT setup: full fine-tuning of Qwen-2.5-Coder models at 7B, 14B and 32B, 2 epochs, batch size 8, learning rate 1e-5, warmup ratio 0.1, 20K context. The execution-free verifier was LoRA at rank 64 on a 14B base over about 5,700 balanced trajectories.
- The arXiv abstract page for this version still carries the earlier names for the dataset and the curation recipe; the paper body uses R2E-Gym and SWEGen. Read the body, not the listing blurb.

## Evidence from the paper
- Environments were procedurally curated from commits, with fail-to-pass tests generated where the commit shipped none, yielding more tasks than an issue-linked pipeline over the same repositories. Removing repositories overlapping the evaluation benchmark then cut that pool by nearly half, and all reported training used the reduced pool.
- Rejection sampling against the environments' tests is the only training-data filter applied, and its yield was low: roughly 3,300 kept trajectories from 2,048 of 4,578 environments.
- Models trained on backtranslated synthetic problem statements matched models trained on real GitHub issues at an equal trajectory count, so the synthetic route did not cost quality.
- Keeping the agent's reasoning as a training target beat training on actions alone by several points of resolve rate.
- Execution-based and execution-free verifiers both plateaued near the same Best@K value while combining them rose well above it, which is the paper's argument that their errors are independent rather than that either is better.
- The two verifiers were shown to fail in specific, named ways: generated tests mostly do not discriminate between correct and incorrect patches, occasionally invert the ranking, and the learned scorer attends to agent thoughts over the patch itself.

## Source paper
- **Title**: R2E-Gym: Procedural Environments and Hybrid Verifiers for Scaling Open-Weights SWE Agents
- **Year**: 2025
- **Venue**: arXiv preprint (cs.SE)
- **Paper ID**: arxiv-2504.07164v1
- **URL**: https://arxiv.org/abs/2504.07164
- **arXiv ID**: 2504.07164v1
