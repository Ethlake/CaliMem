# Scaling Instruction-Finetuned Language Models

## One-line decision
Use this as a prior on **task diversity inside one source** — the majority of the task-count gain arrives by 282 tasks and the remaining 1,554 buy about a point — and as the origin document for FLAN-derived rows in any modern mixture; do not use it as a selection method, because it selects nothing: it adds every task it can find and caps the large ones.

## Skill metadata
- **Skill type**: mixture-composition prior — task diversity and per-task capping, not row scoring
- **Paper kind**: empirical-study (two scaling ablations and one data-composition ablation; the artifact it produces is a checkpoint family, not an algorithm)
- **Actionability**: medium — the task-count curve is a real prior on within-source spread and the CoT ablation is a real warning about zeroing a format; neither is a selection criterion, and the curve was never measured below 8B
- **Evidence quality**: full_paper

## Goal
Establish how held-out performance moves as the number of instruction-finetuning tasks and the model size grow, and show that including a small chain-of-thought submixture is necessary to keep reasoning ability that non-CoT finetuning otherwise destroys.

## Problem signature
- Modality: text instruction data, templated per task. Zero-shot and few-shot formats, with and without chain-of-thought — four format combinations.
- Data state: **fully labelled by task.** Every example carries a task identity, a source dataset, and a hand-written template. This is the input most repackaged mixtures no longer have: FLAN-derived rows typically arrive as one source string with no task label.
- Scale regime tested: **1,836 tasks from 473 datasets in 146 task categories**, with the task-count ablation at 0 / 9 / 89 / 282 / 1,836 tasks. Model sizes span 80M to 540B (Flan-T5 80M/250M/780M/3B/11B; Flan-PaLM 8B/62B/540B), but the **task-count curve exists only at 8B, 62B and 540B** — every sub-8B cell was trained on the full mixture only.
- Selection budget: **none.** Sampling is by example count per task under a per-mixture cap; nothing is scored, ranked, or filtered, so there is no selection ratio to compare against.
- Evaluation: held-out only — MMLU (57 tasks, 5-shot), BBH (23 tasks, 3-shot), TyDiQA (8 languages, 1-shot), MGSM (10 languages, 8-shot). The headline "normalized average" macro-averages six normalised scores, **half of which are CoT-prompted**.

## Use when
- You are deciding how to spend a quota *inside* a task-structured source and want a published shape for "does covering more distinct tasks help". The task-count table is that shape, and it saturates.
- You are considering zeroing a whole format or skill from a mixture. §4.2 is the counterexample: finetuning on non-CoT data alone **degrades** held-out CoT performance below the model's own pre-finetuning ability, and nine CoT datasets at 1.8–3% of the mixture were enough to prevent it.
- You want a sub-1B cell where instruction finetuning raised MMLU substantially. The Flan-T5 ladder has one — read the caveats first, because the conditions are unusual.
- You need provenance for FLAN-derived rows when reasoning about evaluation overlap. §4.1 states the GSM8K training set is inside this finetuning mixture. Whether that survived into a downstream repackaging is a check, not an assumption.

## Do not use when
- You want a way to pick rows. There is no scoring function, no ranking, no quality signal, and no ablation of *which* examples within a task to keep. Every example-level decision in this paper is a cap.
- You want a magnitude at small scale. The task-count ablation was run only at 8B and above, and the sub-8B ladder was trained on the full task count only.
- Your evaluation is direct-answer at small scale. App. A.2 reports that non-instruction-finetuned models benefit from CoT prompting on BBH only at 62B or larger, yet half this paper's headline metric is CoT-prompted.
- You want the released data recipe. This paper describes the collection; the public packaging most mixtures actually draw from is the later Flan Collection release, whose own ablations are in a different paper.

## Required inputs
- **task-labelled instruction data.** The whole method is a partition by task plus templates.
- **~10 hand-written instruction templates per task** (§2.1, for the CoT mixture; the other three submixtures reuse templates supplied by their original creators).
- **a per-mixture example cap** and a proportion vector over submixtures.
- **a pretrained base model** and full-parameter finetuning capacity. Nothing here is LoRA and nothing is parameter-efficient.

## Optional inputs
- **a chain-of-thought submixture**, if held-out CoT ability matters — nine datasets, 74,730 examples, 1.8–3% of the mixture.
- **an evaluation-overlap blocklist**: 44 MMLU-related tasks were removed from one submixture because MMLU is an evaluation target.
- **a template-hash key** for recovering task identity when a repackaged source has lost its task labels (Procedure step 5).

## Outputs
- **a task-balanced finetuning mixture**: a proportion vector over submixtures plus a per-task example cap, with no underlying task repeating more than once.
- **a checkpoint family**, one checkpoint per model size chosen by periodic held-out evaluation.
- **a task-count response curve** — the transferable artifact, showing how held-out performance moves as distinct tasks are added.

## Assumptions and prerequisites
- Every example has a task identity, and tasks are the unit that diversity is counted in.
- Task sizes vary by orders of magnitude, so proportional sampling would let the largest tasks dominate; capping is the paper's entire mechanism for preventing that.
- Instruction finetuning mostly teaches *expression* of knowledge already acquired in pretraining. The paper offers this as one of two explanations for saturation, and it implies the knee should move with pretraining scale.
- Held-out generalisation depends on the prompting paradigm matching: "instruction finetuning improves unseen tasks when the unseen tasks are in the same prompting paradigm as the finetuning tasks."

## Procedure
1. **Assemble submixtures by task**
   Action: Combine Muffin (80 tasks: 62 existing plus 26 new, adding dialog and program-synthesis data), T0-SF (193 tasks from T0 that do not overlap Muffin), NIV2 (1,554 tasks), and CoT (9 datasets) — 1,836 tasks in total.
   Why: Task count is the paper's independent variable, and the submixtures are how it is grown.
   Note: **44 MMLU-related tasks were removed** from NIV2 because MMLU is an evaluation target. Do the equivalent removal for whatever you evaluate on.
2. **Cap and weight**
   Action: Set a maximum examples-per-task per submixture — Muffin 30,000, T0-SF 20,000, CoT 100,000, NIV2 5,000 — and a proportion vector over submixtures: **A** = 52/15/3/30% (Muffin/T0-SF/CoT/NIV2) for the scaling and ablation experiments, **B** = 46.0/27.9/1.8/24.2% for everything else. Set relative weights so no underlying task repeats more than once.
   Why: Without caps the largest tasks dominate sampling — App. E notes some translation sets have millions of examples against BoolQ's 9k.
   Note: The A→B change was a one-step hand adjustment made because Proportion A "signaled that the T0 mixture was good for performance". The two are never compared head-to-head in a table.
3. **Finetune**
   Action: Constant learning rate, Adafactor, packing with cross-boundary attention masking, one checkpoint per model chosen by periodic held-out evaluation. Flan-T5 sizes use batch 64 / dropout 0.05 / LR 5e-4 with 98k–14k steps from 80M to 11B; Flan-PaLM 8B and 62B use batch 32 / dropout 0.05 / LR 3e-3 / 40k steps; 540B uses batch 32 / dropout 0.1 / LR 1e-3 / 21k steps.
   Why: Full-parameter finetuning on a capped multi-task mixture is the only training regime the paper's conclusions were measured under.
   Note: Finetuning is a small fraction of pretraining compute — 0.2% to 1.6% of pretraining FLOPs depending on size, and 1.4B finetuning tokens against 780B pretraining tokens.
4. **Evaluate held-out only**
   Action: Score on MMLU, BBH, TyDiQA and MGSM, macro-averaging six normalised scores: MMLU-Direct, MMLU-CoT, BBH-Direct, BBH-CoT, TyDiQA-Direct, MGSM-CoT.
   Why: Every task in the finetuning mixture is excluded from evaluation, which is what makes the task-count curve a generalisation curve.
   Note: Individual benchmarks are *not* monotone in task count; only the six-way aggregate behaves cleanly.
5. **Recover task identity when the labels are gone**
   Action: For a repackaged FLAN-derived source with no task label, exploit the fact that the examples are template-generated and the template text repeats verbatim across examples of the same task: normalise the first user turn for whitespace and case, key each row on a hash of its first *k* and last *k* tokens, sweep *k*, and group. Report the cluster-size histogram, the number of distinct clusters, and how many clusters a proportional draw of that source's quota touches.
   Why: It converts this paper's task-count claim into something testable on data whose task partition was lost in redistribution.
   Note: The recovered clusters are a proxy of unknown fidelity, not the paper's tasks. Sweep *k* and confirm the cluster count is stable across a range, or the arm measures the key rather than the tasks.

## Parameters to set
- **number of finetuning tasks** — Role: the paper's independent variable. How to set: maximise coverage, but expect diminishing returns. Default/range: 0 → 9 → 89 → 282 → 1,836. Effect: steep to ~282, then flat. Figure 4's x-axis includes 682, but the table has no 682 row and the figure is an image, so those values are unrecoverable.
- **per-task example cap** — Role: prevent large tasks from dominating sampling. How to set: one cap per submixture, sized to the submixture's task granularity. Default/range: Muffin 30,000 / T0-SF 20,000 / CoT 100,000 / NIV2 5,000. Effect: this is the paper's entire mechanism for balancing task size, and it needs no model to apply.
- **submixture proportions** — Role: how budget is split across the collections. How to set: hand-tuned, one adjustment. Default/range: A 52/15/3/30% vs B 46.0/27.9/1.8/24.2%. Effect: unmeasured — the two proportions are never compared directly.
- **templates per task** — Role: format diversity within a task. How to set: around ten, hand-written. Default/range: authored for the nine CoT datasets; supplied by the original creators elsewhere. Effect: unablated as an independent variable.
- **format mix** — Role: with/without exemplars crossed with with/without CoT, plus exemplar-only formats carrying no instruction. How to set: cover all four combinations. Default/range: only the nine CoT datasets ever use CoT formats. Effect: the paper's generalisation claim is paradigm-matched, so the format mix determines which held-out formats transfer.

## Validation checks
- **Report the number of distinct task clusters and the cluster-size histogram before proposing any within-source diversity arm.** Compare against this paper's 1,836 tasks / 473 datasets / 146 categories — that is the density the curve was measured at.
- **Report the cluster coverage of a proportional draw.** If a proportional draw already touches most clusters, you are on the flat part of the curve by construction and a round-robin arm should be predicted to do nothing. Predicting nothing and observing nothing is still a result; predicting nothing and observing a large move means the mechanism is not what you think.
- **Sweep the template-key length and confirm the cluster count is stable** across a range. A count that moves sharply with *k* means the key is splitting one task or merging several.
- **Check whether CoT-formatted rows survived into your slice at all**, by grepping for the nine CoT dataset names and for CoT-style solution formatting. It bears on the format warning and on evaluation overlap alike.
- **If a source quota is changed at all, hold every other source constant and record total training tokens.** Template-generated rows are short relative to long-form sources, so a quota reallocation is also a token-budget change.

## Failure modes
- **Reading this as a selection paper.** It ranks nothing. Its example-level policy is "take up to N per task". Presenting a within-source spread arm as "the FLAN method" overstates what is here.
- **Importing the 282-task threshold as a number.** 282 is a count of *tasks in this collection*, measured at 8B and above. The transferable claim is the *shape* — steep then flat — not the location of the knee.
- **Attributing the saturation to diversity.** §3 offers two explanations and does not decide between them; the second (finetuning surfaces pretrained knowledge, 1.4B finetuning tokens against 780B pretraining tokens) predicts the knee moves with pretraining scale.
- **Trusting a single benchmark's task-count curve.** Two of the four benchmarks are non-monotone in task count at 8B — one peaks at nine tasks. Only the six-way normalised average behaves cleanly.
- **Quoting the CoT ablation's magnitudes.** Its numbers do not exist in the text; Figure 5 is a line plot with no numeric table and no alt text. Any specific value attributed to "non-CoT only" is fabricated.
- **Assuming the sub-1B gains are available to you.** They are full-parameter finetunes of LM-adapted encoder-decoders whose baselines sat at chance, on a mixture drawing from 1,836 tasks. Small-scale *selection* studies frequently report MMLU falling; these results do not contradict them, because the two measure different things — massive multi-task finetuning lifting a near-random model, versus the marginal effect of curating a small set for a model already instruction-shaped.
- **Forgetting that GSM8K training data is inside this mixture.** The paper flags it for its own GSM8K result; it remains a live evaluation-overlap question for any downstream repackaging.

## Adaptation notes for instruction data selection
- **Its useful content is a prior on task diversity within a source, not a method.** The one question it can help answer is whether a source's quota should cover as many distinct tasks as possible or be drawn uniformly, and the curve predicts "it barely matters once coverage is broad" — a **cheap negative prediction**, the most valuable kind at a small budget, because confirming it costs one histogram and no training run.
- **The per-task cap is the one operational idea that transfers directly.** It exists because "some WMT translation datasets have millions of examples compared to BoolQ, which has 9k". Any pool with an order-of-magnitude spread in source size has the same pathology, and a quota vector is the same device. This is published support for capping large sources rather than sampling proportionally, from a group that had every incentive to use all their data.
- **The CoT ablation is an argument against zeroing a format.** Nine datasets at 1.8–3% of the mixture were load-bearing for a whole class of held-out evaluation, and removing them made the model *worse than not finetuning at all* on that class. Note the asymmetry that makes it usable: the remedy was **a small nonzero share**, not a large one — which is the general case for any capability whose only carrier is a small slice of the pool.
- **The generalisation claim is about format, not content.** "Instruction finetuning improves unseen tasks when the unseen tasks are in the same prompting paradigm as the finetuning tasks." Any format-shaped evaluation failure — constraint following, structured output — should therefore be read as a question about which source carries that *format*, not about overall data quality. The structural parallel to the CoT result is close enough to state and far too loose to attach a number to.
- **The sub-1B evidence gap is specific and worth naming in any writeup.** Two sub-3B cells bracket most small models and both show large MMLU gains from massive multi-task finetuning, but neither was run at any task count other than the maximum. So this paper supports "instruction data helps a small model on MMLU" and is silent on "*more distinct tasks* help a small model on MMLU" — and the second claim is what any within-source diversity arm rests on.
- **Multi-turn, refusal, multilingual chat and constraint-following are all outside this paper.** Its four benchmarks are MMLU, BBH, TyDiQA and MGSM; the last two are multilingual QA and math, not open-ended multilingual chat.
- **Provenance note to carry into any FLAN arm.** Modern mixtures draw FLAN rows from a later re-release that repackages the collection this paper built, so those rows are a subsample of a re-release, twice removed from the 1,836-task partition the curve was measured on. Treat recovered clusters as a proxy for tasks and say so.

## Implementation notes
- **Nothing in the paper is a computation over a pool**, so there is no selection cost to quote. Its own reported training compute is the finetuning share: 0.2%–1.6% of pretraining FLOPs depending on model size, and 1.4B finetuning tokens against 780B pretraining tokens. The largest model's finetune was ~512 TPU v4 chips for 37 hours.
- **The executable part is cheap and scales linearly in rows.** Normalising a user turn and hashing a fixed-length prefix/suffix key is one pass over short strings — seconds for a source of tens of thousands of rows, pure Python, no model. Sweeping the key length and reporting cluster-size histograms at each value is minutes.
- **The cost of the actual test is one training run**, because the two arms differ only in the rows of a single source while everything else is held fixed. That is the reason to run the histogram *first*: if a proportional draw already touches most clusters, the lever has no room and the run is saved.
- **The recovered cluster ids are a reusable artifact** — roughly one integer per row, model-independent, valid for every later run and unaffected by any model or embedding cache invalidation.

## Evidence from the paper
- **The task-count curve saturates, and that is the paper's transferable finding.** Going from 282 to 1,836 tasks — a **6.5x** increase — moved the normalised average by about one point at each of 8B, 62B and 540B, roughly 9–11% of each model's total finetuning gain. The paper's own reading: "the majority of the improvement comes from using up to 282 tasks."
- Two explanations are offered for that saturation and the paper does not choose between them: the extra tasks are not diverse, or finetuning mostly teaches expression of knowledge already in pretraining — which fits the 1.4B-vs-780B token ratio.
- **A tiny task count is not enough and can actively hurt.** The CoT-only mixture of nine tasks gained little overall while MMLU-Direct and BBH-Direct both *fell below* the un-finetuned baseline at more than one model size.
- **Individual benchmarks are not monotone in task count.** One benchmark peaks at nine tasks and is lower at every larger mixture; another is non-monotone across the sweep. Only the aggregate is clean, which is a warning against reading a single-benchmark task-count curve.
- **The chain-of-thought ablation is the format warning.** Combined CoT and non-CoT finetuning beat CoT-only on CoT benchmarks and did not compromise non-CoT benchmarks; but "it is critical to finetune on some CoT examples in order to keep such reasoning abilities, because finetuning on only non-CoT degrades performance on CoT by a substantial amount". The nine CoT datasets are 74,730 examples, 1.8–3% of the mixture. Its actual values are not recoverable — Figure 5 has no numeric table.
- **Instruction finetuning lifts small models a long way from a near-chance baseline**, with the largest *absolute* normalised-average gains at the smallest sizes tested; but the *relative* reduction in error rate runs the other way, larger at 540B than at 8B. Every sub-8B cell used the full 1,836-task mixture, so none of these speak to task count.
- The evaluation is held-out by construction, with 44 MMLU-related tasks removed from the mixture — but §4.1 concedes the GSM8K training set is inside the finetuning mixture, which the paper flags when reporting its own GSM8K number.

## Source paper
- **Title**: Scaling Instruction-Finetuned Language Models
- **Year**: 2022 (v5, 06 Dec 2022; v1 20 Oct 2022)
- **Venue**: no venue given on the arXiv page
- **Paper ID**: arxiv-2210.11416v5
- **URL**: https://arxiv.org/abs/2210.11416
- **Full text read**: https://arxiv.org/html/2210.11416 (LaTeXML full text, incl. Appendices A–K)
- **Checkpoints released by authors**: Flan-T5 80M–11B, via the t5x model docs
- **Not recoverable from the HTML**: Figures 4, 5, 6, 8, 9 are plots with no numeric tables and no alt text — the 682-task point, all CoT-ablation values, and the zero-shot BBH bars are quoted only where the prose states a value.
