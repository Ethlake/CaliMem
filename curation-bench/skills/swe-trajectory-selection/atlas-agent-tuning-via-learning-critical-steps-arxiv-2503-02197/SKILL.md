# ATLaS: Agent Tuning via Learning Critical Steps

## One-line decision
Use this skill when you hold expert agent trajectories worth imitating and want the SFT loss restricted to the few steps the student cannot already produce for itself. Avoid it when your trainer scores whole sequences, because ATLaS selects inside a trajectory and never removes a row.

## Skill metadata
- **Skill type**: within-trajectory-step-selection
- **Paper kind**: operational-method
- **Actionability**: high
- **Evidence quality**: full_paper

## Goal
Have an LLM mark the steps of each expert trajectory that decide the outcome, train on those steps alone, and keep the remaining steps in the sequence as unscored context — so the student learns the decisions instead of cloning the expert's every move.

## Problem signature
- Modality: ReAct-format rollouts — thought, action, observation per step — in interactive environments.
- Data state: trajectories already treated as expert demonstrations; no step-level labels of any kind.
- Scale regime: a public multi-environment expert release, a few hundred to a few thousand trajectories per environment across ten held-in environments.
- Model requirement: an LLM selector able to read a whole trajectory, plus a trainer that applies loss to a chosen token subset.

## Use when
- **Your trainer can mask loss over part of a sequence.** This is the gate on the entire method. ATLaS keeps every trajectory intact and changes only which tokens are scored, so a pipeline that can drop whole rows but not mask inside them gets nothing from this recipe — there is no whole-row variant to fall back on.
- Trajectories are long enough that most steps are routine — navigating, re-reading, formatting — and a minority carry the decision.
- You have no reference solution. The selector reads the trajectory only; nothing here consults a gold patch, a test result, or a value estimate.
- You want a cheaper backward pass as well as a cleaner target, since loss covers a fraction of the tokens.

## Do not use when
- The pool is not expert. ATLaS assumes the demonstrations are worth imitating and asks only which parts to imitate; it is not a verifier and never checks whether the task succeeded.
- Your selector is a mid-tier open model. Substituting Llama-3.1-70B-Instruct for GPT-4o produced a worse dataset on all three tasks tested, with the weaker selector admitting non-critical steps.
- Steps are not individually addressable in your logs. The selector returns step indices, so the trajectory must already be segmented into steps.
- Trajectories exceed the selector's context. The method has no windowing scheme.

## Required inputs
- **expert_trajectories**: full rollouts in ReAct form, with steps delimited and indexable.
- **selector**: an LLM that reads a trajectory and returns critical step indices (paper default: GPT-4o).
- **max_ratio**: the cap on the fraction of steps the selector may mark.
- **masking_trainer**: SFT that computes cross-entropy over a token subset.

## Optional inputs
- **task_instruction**: environment and objective text, given to the selector as context for what a step contributed.
- **rollout_environment**: only if you want to check selections against a rollout-based value estimate; it is not part of the method.

## Outputs
- **critical_step_indices**: per trajectory, the marked steps, each tagged with one of four categories.
- **loss_mask**: thought and action tokens of marked steps; every other token stays in the sequence, unscored.

## Assumptions and prerequisites
- The base model can already generate the non-critical steps unaided, so supervising them buys nothing and costs generalization.
- Criticality is a semantic property of a step in its trajectory, recoverable by reading rather than only by rollout.
- Difficulty is not criticality: the tokens hardest for the base model to predict are hard partly because of expert idiosyncrasy.
- Observations are environment text the model never generates, so they are context in every condition and never a target.

## Procedure
1. **Fix the four categories before prompting**
   Action: Define Plan Creation (forming sub-goals from prior observations and the final objective), Critical Observation (extracting the environment information that changes the strategy), Critical Action (the decisive move that advances the task), and Self Correction (recognizing a failure and adjusting the approach).
   Why: Step-level selection has no instance-level analogue to fall back on; without a taxonomy the selector drifts toward whatever looks eventful.
   Note: These four were derived empirically from expert trajectories with dense rewards. They are a checklist inside the prompt, not a classifier you train — but the category tag comes back attached to each index, and it is the only handle you have for auditing what got selected.
2. **Make the selector summarize before it selects**
   Action: In one prompt, have the selector read the trajectory, write a high-level plan with sub-goals, then mark critical steps against that plan and assign each a category.
   Why: A step's importance is defined relative to the plan it serves; asking for indices directly leaves the selector no representation of the plan to judge against.
   Note: Summarize-then-select happens inside a single call, so the cost stays at one selector pass per trajectory. The paper's exact prompt is in an appendix figure that carries no text in the HTML rendering and is not recoverable from it.
3. **Cap the selection ratio in the prompt**
   Action: Instruct the selector to mark at most m percent of the trajectory's steps and to return their indices.
   Why: Unbounded, the selector marks too much and the method collapses back toward full-trajectory cloning.
   Note: The cap behaves as a ceiling, not a quota. Raising m above 30% barely increased the number of steps the selector actually marked, so measure the realized ratio rather than assuming the budget is spent.
4. **Keep the whole trajectory, mask the rest**
   Action: Build the training sequence from the complete original trajectory. Compute teacher-forced loss on the thought and action tokens of marked steps only; unmarked steps stay in the input with no loss.
   Why: Deleting unmarked steps would break the prefix that marked steps are conditioned on, and a marked step is only learnable given what preceded it.
   Note: Both halves of a marked step are targets — the reasoning and the action. Scoring the action alone drops the reasoning supervision the paper's thought-level objective depends on.
5. **Sweep the ratio against a random control**
   Action: Train at several values of m, run a matched random-step condition at each, and take the peak.
   Why: The budget alone moves the score, so a ratio sweep without a control cannot tell you whether the selector is doing work.
   Note: The paper swept 10, 20 and 30% and settled on 30%, which beat training on 100% of steps on both held-in and held-out evaluation. Random selection improved steadily with ratio and never reached the matched critical-step condition.

## Parameters to set
- **max_ratio (m)** — Role: ceiling on marked steps per trajectory. How to set: sweep, take the peak, and check the realized ratio against the cap. Default/range: 30%; the paper swept 10, 20, 30%. Effect: below the peak supervision is too thin; above it the selector stops adding steps, so a larger cap mostly wastes prompt budget rather than helping.
- **selector** — Role: identifies and categorizes critical steps. How to set: use the strongest instruction-following model you can afford and spot-check its output against the taxonomy. Default/range: GPT-4o. Effect: dominates dataset quality; the one open substitute tested degraded results on every task it was tried on.
- **loss_scope** — Role: which tokens inside a marked step are scored. How to set: score the thought and the action; leave observations unscored. Default/range: thought + action. Effect: narrowing to the action removes the reasoning supervision; widening to observations trains the model to predict environment text.
- **step_granularity** — Role: what counts as one indexable step. How to set: one thought-action-observation triple, matching the format the model will be evaluated in. Default/range: per ReAct step. Effect: coarser units bundle routine actions with the decisive one and dilute the mask.

## Validation checks
- Compare the realized fraction of marked steps against m. Well under the cap means the selector has saturated and a larger cap will not help.
- Read the category mix. A selection dominated by Critical Action with almost no Plan Creation or Self Correction usually means the selector marked visibly consequential moves and skipped the reasoning around them.
- Run a matched random-selection condition at the same ratio; if the critical-step run does not clear it, the selector is not selecting.
- Train on the complement — the unmarked steps, same count. The paper's non-critical condition came out worse than training on everything, which is the sharpest available evidence that the selector separated the pool rather than merely shrinking it.
- Restart the base model from a marked step mid-trajectory and see whether it finishes the task. Large gains from that seeding confirm the marked step was the part the model needed.

## Failure modes
- Ranking steps by base-model perplexity is not a substitute. The paper ran a top-30%-perplexity baseline and it performed poorly: perplexity conflates step importance with expert idiosyncrasy, so it selects for mimicking the expert's distribution.
- A weak selector pads the selection with routine steps and the fine-tuned agent underperforms.
- Selection is purely semantic, which the paper names as a limitation: nothing verifies that a marked step actually changed the outcome.
- The selector call runs on the whole pool before any pruning, so cost scales with pool size, not with the retained fraction — and in the default configuration that cost is a closed-model API bill.
- Held-out gains depend on not over-fitting the expert distribution. Push the ratio toward 100% and the method degenerates into the full-trajectory baseline it is meant to beat.

## Adaptation notes for SWE trajectory selection
- The paper's environments are games, tool APIs and web shopping, not repositories. The mechanism transfers because it depends only on step structure, but no SWE-domain result is reported and none should be assumed.
- Nothing here needs a reference patch. That is the practical difference from segment-level SWE recipes that hand a gold diff to the judge: this selector reads the trajectory alone, so it applies to rows whose gold patch you do not hold.
- The four categories map onto SWE behavior directly — deciding where to look, reading the traceback or failing assertion that localizes the bug, making the edit, and recovering after a test still fails. Rewrite the category text in repository terms before prompting; the taxonomy transfers, the wording does not.
- SWE trajectories run longer than the paper's, often tens of steps and tens of thousands of tokens, so the selector's context is the binding constraint and a windowing scheme has to be added rather than adapted.
- If your pool mixes resolved and unresolved rows, filter on the outcome column first. ATLaS presumes expert demonstrations and has no step-level route to recovering a failed trajectory.

## Implementation notes
- One selector pass per trajectory over the entire pool; selection precedes any pruning and there is no cheaper pre-filter in the recipe.
- Training cost falls with the retained fraction because the backward pass covers fewer tokens, while the forward pass still covers the full sequence — the saving is real but partial.
- Cache indices and category tags. A ratio sweep then only re-masks; changing m means re-running the selector over the whole pool.
- The paper's SFT configuration: Adam, learning rate 2e-5, cosine schedule, 3 epochs, warmup ratio 0.03, batch size 128, maximum length 8192, PyTorch FSDP on four A100 80GB GPUs, roughly eight hours for an 8B model.
- The rollout-based alternative is priced out in the paper: estimating step values over a 2,000-trajectory pool averaging 25 steps needs at least 6.5x10^5 environment inferences, which is why the LLM selector exists.

## Evidence from the paper
- The pool was a public multi-environment expert trajectory release spanning ten held-in environments; four further environments were held out entirely and never trained on.
- Training on 30% of steps beat training on 100% on both held-in and held-out evaluation, and the gain held across three base model families. The held-out result is the load-bearing one: the discarded supervision was costing generalization, not just compute.
- Random steps at 10, 20 and 30% improved with ratio but stayed below matched critical-step selection, and training on the unselected complement was worse than training on the whole pool. Direction of selection matters, not only budget.
- A perplexity-ranked top-30% baseline performed poorly, which is the paper's argument that generation difficulty is the wrong proxy for criticality.
- On the two environments where rollout-based value estimation was tractable, LLM-selected steps and value-difference-selected steps trained models of comparable quality, supporting the claim that a reader's judgment approximates step value in the underlying MDP.
- Restarting the base model from an identified critical step rather than from the task start raised completion sharply on two environments, evidence that the model handles unselected steps unaided.

## Source paper
- **Title**: ATLaS: Agent Tuning via Learning Critical Steps
- **Year**: 2025
- **Venue**: ACL 2025
- **Paper ID**: arxiv-2503.02197v2
- **URL**: https://arxiv.org/abs/2503.02197
- **arXiv ID**: 2503.02197v2
