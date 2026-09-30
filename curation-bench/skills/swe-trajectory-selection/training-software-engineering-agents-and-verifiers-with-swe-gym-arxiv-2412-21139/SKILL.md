# Training Software Engineering Agents and Verifiers with SWE-Gym

## One-line decision
Use this skill when you must decide how many agent trajectories to train on and how to deduplicate them, because it supplies both a per-instance capping rule and a subsample-and-retrain protocol for reading the data-scaling curve. Avoid it when you cannot fine-tune repeatedly, since the protocol measures the curve rather than predicting it.

## Skill metadata
- **Skill type**: trajectory-scaling-and-deduplication
- **Paper kind**: operational-method
- **Actionability**: high
- **Evidence quality**: full_paper

## Goal
Establish, by rejection-sampling fine-tuning on execution-verified agent rollouts, how far a small code LM improves as trajectory count grows, and which deduplication axis — trajectories, unique task instances, or repositories — binds first.

## Problem signature
- Modality: interleaved observation/action agent trajectories from a bash-and-editor scaffold.
- Data state: rollouts over real GitHub issues, each labelled resolved by unit tests in a prepared container.
- Scale regime: hundreds to low thousands of successful trajectories over a low double-digit repository count.
- Model requirement: a code LM to fine-tune; a strong teacher LM to produce rollouts.

## Use when
- You need to know whether adding trajectories still helps before spending on more of them.
- Your pool contains several successful rollouts of the same task instance and you must choose how many to keep.
- You want to compare deduplication axes rather than assume one.

## Do not use when
- You cannot run the fine-tune-and-evaluate loop several times; the scaling curve is measured, not extrapolated.
- Your pool has no resolved label, so rejection sampling has nothing to filter on.
- You intend to reuse the verifier half offline — it is an inference-time reranker and needs fresh rollouts.

## Required inputs
- **task_instances**: repository-level issues with pre-installed dependencies and validated unit tests.
- **teacher_rollouts**: trajectories sampled from strong models at varied temperature, each with a resolved label.
- **base_model**: an instruction-tuned code LM to fine-tune.
- **held_out_benchmark**: a resolve-rate evaluation the fine-tuned agent can be scored on.

## Optional inputs
- **on_policy_rollouts**: trajectories sampled from the model being improved, for iterative rounds.
- **verifier_model**: a separately fine-tuned scorer, used only if you can afford k rollouts per test instance.

## Outputs
- **capped_sft_set**: successful trajectories, deduplicated by a per-instance cap.
- **scaling_curve**: resolve rate as a function of subset size along each deduplication axis.
- **fine_tuned_agent**: the policy trained on the selected subset.

## Assumptions and prerequisites
- Success probability per task follows a long tail: a few easy tasks are solved on nearly every attempt.
- Trajectory count, unique-instance count and repository count can be varied independently by subsampling.
- Resolve rate is noisy at small scale, so read trends across several subset sizes rather than single points.
- Trajectories must fit the training context window; overlong ones are dropped, not truncated.

## Procedure
1. **Assemble execution-verified task instances**
   Action: Extract repository-level issue instances, pin each to a version, build a container with dependencies installed, and keep only instances where the human gold patch makes previously failing tests pass.
   Why: The resolved label that every later step filters on is only meaningful if the environment is reproducible.
   Note: This is the expensive step, not the sampling — the authors spent roughly 200 human annotation hours and 10,000 CPU core hours to reach 2,438 validated instances from 11 repositories, and the images total about 6 TB.
2. **Rejection-sample rollouts from strong teachers**
   Action: Run the agent scaffold with strong proprietary models at several temperatures over the instance set, saving every trajectory with its outcome.
   Why: Filtered behaviour cloning needs a surplus of attempts so that the successes can be selected from them.
   Note: The authors' 491 successes were bounded by compute, not by the instance pool. Sampling at more than one temperature is what produces multiple distinct successes for the same instance.
3. **Keep only successful trajectories**
   Action: Discard every rollout whose final patch did not pass the tests.
   Why: This is the entire policy-improvement algorithm — filtered behaviour cloning on successes.
   Note: Successes here averaged about 19 turns and 19,000 tokens; check that ceiling against your training context length before selecting, since overlength rows will be dropped anyway.
4. **Cap successes per task instance**
   Action: Group by task instance, rank the successes within each group by the number of model response rounds preferring fewer, and keep at most c per group.
   Why: Repeated sampling over-represents easy tasks; capping trades total rows for task coverage.
   Note: A cap of 2 slightly outperformed keeping everything while using roughly a third of the rows. A cap of 1 shrank the set enough to lose performance, so the cap is a balance point, not a monotone "smaller is better".
5. **Fine-tune and evaluate**
   Action: Fine-tune the base code LM on the capped set and score resolve rate on the held-out benchmark, also logging empty-patch and stuck-in-loop rates.
   Why: Resolve rate alone hides how the model failed; the two auxiliary rates show whether training taught it to act at all.
   Note: Fine-tuning on a few hundred trajectories moved a 32B base from 7.0% to 20.6% resolve rate on the verified held-out split, while cutting empty patches and loops — so most of the gain arrives early, and the curve should be read against that baseline.
6. **Measure the scaling curve by subsampling**
   Action: Retrain at 25%, 50% and 100% of the pool under three sampling rules — random over trajectories, one success per instance, and whole repositories added in order — and plot resolve rate against subset size.
   Why: The three rules separate "more rows", "more distinct tasks" and "more repositories", so you learn which axis is actually binding.
   Note: Run it in this order. Random-over-trajectories is the cheapest and if it has not flattened at full pool size, the other two axes are not your bottleneck either.
7. **(Inference-time only) train a verifier**
   Action: Fine-tune a scorer on balanced successful and unsuccessful trajectories to emit a success token, then rerank k fresh rollouts at test time.
   Why: It converts extra inference compute into resolve rate when you can sample repeatedly.
   Note: This is not a subset-selection method. It scores candidates produced by the policy at test time, so it cannot run against a static pool in place of selection. Its curation recipe does transfer: the authors capped successes per instance at 2 here too, balanced successes against failures, and kept only trajectories under 32k tokens.

## Parameters to set
- **per_instance_cap** — Role: Maximum successes kept per task instance. How to set: Sweep 1, 2, 3 and no cap; pick by held-out resolve rate. Default/range: 2; 1-3. Effect: Too low starves the set; too high skews it toward tasks solved on every attempt.
- **within_group_ranking** — Role: Which successes survive the cap. How to set: Rank by number of model response rounds, preferring fewer. Default/range: fewest-rounds-first. Effect: Biases the retained set toward efficient solves rather than long wandering ones.
- **subset_fractions** — Role: Points at which the scaling curve is sampled. How to set: Retrain at a few fractions of the pool. Default/range: 25%, 50%, 100%. Effect: Too few points cannot distinguish a flattening curve from noise.
- **teacher_provenance** — Role: Which model generated a trajectory. How to set: Prefer off-policy trajectories from strong teachers; add self-generated ones only if measured. Default/range: strong-teacher only for policy training. Effect: Mixing self-generated successes into the policy set cut resolve rate roughly in half in this paper.

## Validation checks
- Empty-patch rate and stuck-in-loop rate both fall after fine-tuning; if they do not, the format or the scaffold is mismatched.
- The capped set still covers most task instances, not just the easy tail.
- The curve at 100% of the pool has not flattened before you conclude that more data will not help.
- No selected trajectory exceeds the training context window.

## Failure modes
- Easy-data bias: without a cap, tasks solved on nearly every attempt crowd the set.
- Reading saturation off two points; resolve rate is noisy enough at these scales to fake a plateau.
- Confusing "random beats deduplicated" with better efficiency — in this paper it followed from the deduplicated set simply being smaller.
- Adding self-generated successes to the policy training set degraded it sharply, so provenance filtering matters even among resolved rows.

## Adaptation notes for SWE trajectory selection
- Group by task-instance id and cap; that is the one selection knob this paper isolates and validates against keeping everything.
- Turn count is the paper's tie-break inside a group. It is computable directly from a stored chat log with no model call, which makes it the cheapest usable quality proxy in an offline setting.
- The resolved column is a hard prerequisite, not a feature to weight — unresolved rows were never trained on for the policy.
- Repository coverage was not the binding constraint at this scale, so spending selection effort on repository balance is likely premature before the trajectory-count curve flattens.
- The model column is a real selection axis: keep strong-teacher rows and be cautious about rows generated by a weaker or self-trained policy, even when they are marked resolved.
- The verifier half of this paper is unusable without the ability to run the agent; ignore Best@k when the budget allows a single rollout per instance.

## Implementation notes
- Selection is a group-by plus a sort on turn count; the cost is entirely in the retraining loop that reads the curve.
- Budget one full fine-tune-and-evaluate per curve point per axis, and reuse the same evaluation seed and temperature across points or the curve is unreadable.
- Cache the token length of every trajectory once; the overlength filter is applied repeatedly and is otherwise recomputed.
- LoRA was reported to work as well as or better than full fine-tuning for the verifier, which lowers the cost of the sweeps if the same holds for the policy.

## Evidence from the paper
- Scaling the number of randomly sampled training trajectories improved resolve rate consistently with no sign of saturation at the largest size tested, which was 491 trajectories — the ceiling was the sampling budget, not the environment.
- Because the curve was only read at 25%, 50% and 100% of 491 trajectories, "no saturation" is established over a range of roughly 120 to 500 trajectories and says nothing about behaviour an order of magnitude higher.
- Deduplicating to one success per instance left 294 trajectories and performed comparably to random sampling where the two overlap; random ended higher mainly because it kept more rows, so instance and repository diversity were not the bottleneck at this scale.
- Adding whole repositories in order was slightly stronger than instance deduplication at the smallest subset, suggesting complete repository coverage gives a more coherent signal early on.
- A per-instance cap of 2 slightly beat using every success while training on far fewer rows; a cap of 1 was worse, so the cap trades bias against size rather than simply shrinking the set.
- Fine-tuning on a few hundred successful trajectories raised a 32B base model's resolve rate on the verified held-out split from 7.0% to 20.6%, and cut stuck-in-loop and empty-patch rates.
- The verifier improved results only by reranking multiple fresh rollouts, and it recovered only about half the headroom between single-shot and pass@k — it is an inference-time technique, not a data-selection signal.
- Mixing self-generated successful trajectories into the policy training set dropped resolve rate from 15.3% to 8.7%, so a resolved label alone does not make a trajectory worth training on.

## Source paper
- **Title**: Training Software Engineering Agents and Verifiers with SWE-Gym
- **Year**: 2024
- **Venue**: ICML 2025
- **Paper ID**: arxiv-2412.21139v2
- **URL**: http://arxiv.org/abs/2412.21139
- **arXiv ID**: 2412.21139v2
