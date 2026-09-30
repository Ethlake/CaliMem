# SWE-Prime: Fewer Trajectories, Better Performance

## One-line decision
Use this skill when you hold a pool of coding-agent trajectories already verified as resolving their issues and need a small subset that trains better than the whole pool. Avoid it when success has not yet been established, or when you have neither reference patches nor a model able to read a trajectory.

## Skill metadata
- **Skill type**: two-stage-trajectory-and-segment-selection
- **Paper kind**: operational-method
- **Actionability**: high
- **Evidence quality**: full_paper

## Goal
Select a compact, representative subset of already-resolved trajectories, then restrict the SFT loss to the segments inside them worth imitating, so that task success stops being the only supervision signal.

## Problem signature
- Modality: multi-turn agent rollouts — assistant turns carrying tool calls, interleaved with observations — over code repositories.
- Data state: pool already outcome-filtered to test-passing rollouts; no process-quality labels.
- Scale regime: tens of thousands of long-horizon trajectories (paper: 32,161 resolved out of 67,074 rollouts).
- Model requirement: a text embedder for issue clustering, an LLM that can read trajectory windows for Stage 2, and a trainer supporting per-token loss masks.

## Use when
- Execution verification is already done and you suspect the surviving trajectories still differ in process quality.
- Your logs record tool names, tool arguments, and per-call success or failure.
- Your budget is a small fraction of the pool rather than a mild trim.

## Do not use when
- The pool is unfiltered. Stage 1 screens among successes; it is not a verifier and never checks whether the issue was resolved.
- No reference patch exists: it sets the result-quality scope and is also handed to the segment judge.
- Your trainer applies loss to whole sequences. Then only Stage 1 is available, and Stage 1 alone landed on both sides of full-pool SFT across the paper's six model/benchmark cells.

## Required inputs
- **resolved_pool**: full rollouts verified to resolve their issue, with tool-call structure intact.
- **issue_text**: the issue description attached to each trajectory, for clustering.
- **reference_patch**: the gold diff for the instance; used at curation time only.
- **generated_patch**: the diff the rollout produced, for file and line counts.
- **embedder**: sentence encoder for issue text (paper used Qwen3-Embedding-8B).
- **segment_judge**: an LLM that chunks a trajectory into semantic segments and scores each.

## Optional inputs
- **retention_ratio**: the Stage 1 budget, if you want something other than the paper's.
- **score_threshold**: the Stage 2 cutoff, if you re-sweep it.

## Outputs
- **selected_trajectories**: the retained fraction of the resolved pool.
- **segment_annotations**: boundaries, a 0–10 score, and a rationale per segment.
- **token_loss_mask**: assistant-response tokens in selected segments only; everything else stays in the sequence as context.

## Assumptions and prerequisites
- A passing terminal patch does not certify the process that produced it.
- The reference patch is available during curation and never enters the student's context.
- Repeating a tool call with identical arguments in adjacent steps indicates lost track of prior actions, not deliberate retry.
- Reading repository history before editing can expose the fix, so it counts as leakage rather than research.

## Procedure
1. **Compute four process signals from the log text**
   Action: Set S_workflow to 1 if the trajectory inspects the repository before its first edit and runs a test or check after its last edit. Set S_tool to the percentile rank, within the pool, of the trajectory's tool-call success rate. Set S_redundancy to 0 if any adjacent pair of calls shares tool name and arguments. Set S_git to 0 if a Git-history operation exposes reference-patch content before the agent modifies code.
   Why: These cover workflow grounding, execution reliability, interaction efficiency, and behavioral legitimacy — the four ways a successful trajectory can still be a bad demonstration.
   Note: All four are parsed from the trajectory text; no model call is involved. S_tool is pool-relative, so it must be recomputed whenever the pool changes, while the other three are absolute.
2. **Score result quality against the reference patch**
   Action: S_file = min(F_gold/F_model, 1), S_line = min(L_gold/L_model, 1), and S_result = S_file x S_line.
   Why: A fix should be minimal but sufficient; training on over-broad patches teaches the model to over-edit.
   Note: The patch is used only to estimate scope, never compared for content, and the score caps at 1 rather than rewarding patches smaller than gold. Multiplication rather than averaging means a patch scores high only if it is focused in both breadth and size.
3. **Reduce to one trajectory score**
   Action: S_traj = mean of the four process scores and S_result.
   Why: Gives a single ranking key over the pool.
   Note: Weights are equal and untuned. Three of the five terms are binary, so S_traj is coarse and ties are common — which is exactly why the next step ranks inside groups rather than globally.
4. **Cluster issues, then select within clusters**
   Action: Embed each trajectory's issue description, cluster with HDBSCAN, treat each unclustered issue as its own group, rank by S_traj inside every group, and take the top candidates under the budget.
   Why: Ranking globally on quality concentrates the subset on a few issue types and starves coverage.
   Note: HDBSCAN leaves noise points; keeping them as singleton groups rather than dropping them is what protects rare issue types under a tight budget.
5. **Cut retained trajectories into semantic segments**
   Action: Group consecutive steps that share an intent into a segment. Process long trajectories in sliding windows: at each boundary finalize every segment except the last, carry that one into the next window, and re-cut it together with the following steps. Pass a compact summary of the task objective, established facts, and identified risks between windows.
   Why: A single step rarely carries enough context to judge its intent and outcome; a behavior such as tracing a symbol's uses spans several actions and observations.
   Note: This is the first step that requires a model. The carry-over exists because a fixed window can truncate a behavior mid-way, leaving the final segment without the subsequent context that determines its endpoint — scoring it as cut gives an unreliable score.
6. **Score each segment on three criteria**
   Action: Give the judge the issue description, trajectory context, and reference patch; ask for a score in 0–10 plus a rationale, judging contribution to the final fix (localization, context gathering, modification, verification, error recovery), local learnability (a clear evidence-action-feedback pattern from the information available at that point), and behavioral risk (irrelevant exploration, uninformative failures, unsafe operations, hardcoded solutions).
   Why: A trajectory that passes trajectory-level screening still contains segments that execute cleanly and contribute nothing.
   Note: Learnability is judged from the prefix alone while contribution and risk consult the patch — so the judge must be given both, and the two views must not be collapsed. Keep the rationales; they are the audit trail when a class of behavior turns out to be systematically mis-scored.
7. **Mask the loss, keep the context**
   Action: Select a segment when its score meets the threshold. Train cross-entropy over assistant-response tokens in selected segments only, normalized by their count; unselected tokens remain in the sequence.
   Why: Deleting unselected steps would break the causal prefix later steps depend on. Masking removes them as imitation targets while keeping them as conditioning.
   Note: Nothing else about training changes — same optimizer, schedule and sequence length as the unfiltered baseline. Only the data and the mask differ.

## Parameters to set
- **retention_ratio** — Role: fraction of the resolved pool kept by Stage 1. How to set: sweep with Stage 2 disabled, training on complete retained trajectories, and take the peak. Default/range: 10%; the paper swept 5, 10, 20, 30%. Effect: single-peaked, not monotone — too little limits coverage, and going past the peak reintroduces lower-quality and redundant supervision rather than helping.
- **segment_score_threshold** — Role: minimum segment score admitted to the loss. How to set: fix the retention ratio first, then sweep the threshold alone. Default/range: 7 on a 0–10 scale; the paper swept 5 through 9. Effect: also single-peaked — lower keeps low-value supervision, higher discards useful segments.
- **clusterer** — Role: groups issues so selection spreads across types. How to set: HDBSCAN over issue-description embeddings, noise points kept as singletons. Default/range: HDBSCAN. Effect: determines coverage; a coarser grouping (repository, issue label) degrades gracefully if no embedder is available.
- **chunking_window** — Role: how much trajectory the judge sees at once. How to set: as large as the judge's context allows, with the boundary carry-over enabled. Default/range: not reported in the paper. Effect: smaller windows mean more carry-overs and more re-scoring.

## Validation checks
- Inspect cluster occupancy after selection: the subset should span issue groups, not pile into a few.
- Sweep the retention ratio before freezing it, and expect a peak rather than a ceiling — the paper's best ratio was not its largest.
- Measure the trained model on the same process metrics the selection used — redundancy, observe-before-edit rate, tool success rate. All three should move in the intended direction if the supervision landed.
- Watch average interaction turns alongside resolve rate. Turns falling while resolve rate rises is efficiency; both falling is premature termination.

## Failure modes
- Selecting on S_traj alone concentrates the subset on a few issue types; the clustering step exists to prevent exactly this.
- A random subset at the same budget is not a mild loss — in the paper it sometimes trained a model that scored below the untuned base model.
- Stage 1 alone leaves low-value segments inside otherwise sound trajectories, and did not reliably beat training on the entire resolved pool.
- The leakage check keys on Git-history operations revealing patch content; other routes to the answer are not covered.
- Segment scores are only as good as the judge, and the judge sees the reference patch — a judge that over-weights the patch will prune legitimate exploration.

## Adaptation notes for SWE trajectory selection
- Stage 1 is fully computable from the trajectory text plus provenance columns. The four process signals are cheap parsers over a chat log: first-inspection versus first-edit ordering, per-call exit status, adjacent tool-name-and-argument equality, and git subcommands appearing before the first edit.
- The only non-text input Stage 1 needs is the reference patch, and it needs only two counts from it — files touched and lines changed.
- Stage 2 is the part that cannot be reproduced without a model reading trajectory windows, and its loss masking additionally requires a trainer that masks tokens. A LoRA SFT over whole sequences carries Stage 1 only.
- Clustering runs on issue text, not on trajectory content, so instance identity or repository can stand in as a coarser grouping when no embedder is available — the goal is spread across issue types, not a particular clustering.
- The method presumes the pool is already restricted to successes. If your pool mixes resolved and unresolved rows, filter on the outcome column first; nothing in this recipe recovers a failing trajectory.

## Implementation notes
- Compute tool-call success rates over the whole pool before scoring anything, since one term is a percentile rank.
- Order matters for cost: Stage 2 runs one LLM pass per retained trajectory in windows, so running it after Stage 1 confines it to the retained fraction. This ordering is the main cost control in the recipe.
- Cache segment boundaries, scores, and rationales. A threshold sweep then only re-masks; it does not re-judge.
- The paper inherited its training configuration unchanged from the trajectory dataset's released recipe — 131,072-token sequences, batch size 32, AdamW, cosine schedule, peak learning rate 4e-6 — and varied only the data and the mask across conditions.
- The paper does not name the LLM used for chunking and segment scoring, nor the window size; both are unrecoverable from the text.

## Evidence from the paper
- The candidate pool was the resolved subset of a public OpenHands-on-SWE-rebench trajectory dataset: 32,161 of 67,074 rollouts. SWE-Prime kept 10% of the resolved ones.
- Training on that 10% beat training on all 32,161 resolved trajectories across three base models and two benchmarks: more successful trajectories did not mean better supervision. A random 10% of the same pool was far weaker, and in some cells trained a model worse than the untuned base — the budget is not what produces the effect, the selection is.
- Removing Stage 2 lowered resolve rate in every evaluated setting, so segment-level filtering is not subsumed by trajectory-level filtering. Stage 1 alone was not consistently better than full-pool SFT.
- Both hyperparameter sweeps were single-peaked, and the configuration chosen on one model and benchmark transferred unchanged to the other five cells.
- The behavioral analysis showed the trained models changed process, not just outcome: less redundancy, more observing before editing, higher tool success, and fewer interaction turns while resolving more issues.

## Source paper
- **Title**: SWE-Prime: Fewer Trajectories, Better Performance
- **Year**: 2026
- **Venue**: arXiv preprint (cs.SE)
- **Paper ID**: arxiv-2608.27449v1
- **URL**: https://arxiv.org/abs/2608.27449v1
- **arXiv ID**: 2608.27449v1
