# A Survey on Data Selection for LLM Instruction Tuning

## One-line decision
Read this before spending a run, to check whether the move you are about to make is a new mechanism or the same mechanism under a different paper's name; do not read it for a method to implement, because it specifies none of its own.

## Skill metadata
- **Skill type**: taxonomy of instruction-selection methods — a classification and costing aid, not a procedure
- **Paper kind**: survey
- **Actionability**: medium — it classifies and prices a candidate move; it implements nothing
- **Evidence quality**: full_paper

## Goal
Classify any candidate selection move into the field's four families, so that budget is spent on families not yet tried rather than on the tenth variant of a family already measured.

## Problem signature
- Modality: text (instruction, response) pairs. Every method described scores a single `(instruction, response)`; the survey discusses no multi-turn case.
- Data state: a raw pool with no quality labels. The formalism is `S_pi = pi(X)`, `pi* = argmax_pi Q(S_pi)` — the pool is unlabelled and the selector's only feedback is downstream evaluation `Q`.
- Scale regime: models MiniGPT-4 (multimodal), Galactica-1.3B, Llama-7B, Llama2-7B, Llama-13B, Llama2-13B — one row below 7B, nothing else. Named pools LIMA 1,000; DollyV2 15,000; Self-Instruct 52,000; Alpaca 52,002; WizardLM 250,000; P3 (170 NLP datasets x 2,052 prompts). Budgets run 0.5% (coreset) to 20% (DQ), with 5-10% the mode.
- Evaluation: GPT-4-judged win rates over Vicuna/Koala/WizardLM/Self-Instruct/LIMA prompts and MT-Bench, plus absolute benchmarks — MMLU, BBH, DROP, HumanEval, HellaSwag, ARC, TruthfulQA, and the P3 NLI-style sets.
- Model requirement: none for the taxonomy itself.

## Use when
- You are about to commit a run and want to know whether the mechanism is new.
- You have a method name from another card and need to know what it depends on (external API, warm-up training, downloaded checkpoint) before costing it.
- You need the field's own statement of what is unsettled, to avoid re-deriving it.

## Do not use when
- You need an implementable procedure. The survey describes methods, it does not specify them; many of the mechanisms it covers have their own card.
- You need numbers you can trust across methods. The survey's own first open challenge is that no two of those numbers were produced under the same protocol.

## Required inputs
- **candidate_move**: a one-sentence description of what you are about to run, stated as (what feature is computed, what scoring rule ranks it, what model produces the score). The survey classifies "based on what scoring rules the method uses and what model base it employs" — you need both to classify.
- **run_log**: which families have already been spent on.

## Optional inputs
- **availability constraints**: whether an external API, a warm-up fine-tune, or a downloadable checkpoint is reachable — this is what decides which categories are live.
- **budget**: the selection ratio the move will run at, because the survey shows rankings move with it.

## Outputs
- **a category label** (3.1 / 3.2 / 3.3 / 3.4) plus the aggregation used, recorded in the run log.
- **a cost and availability verdict** for that family, from Table 1's scalability column.
- **an evaluation paradigm name** for whatever comparison is about to be run.

## Assumptions and prerequisites
- The move can be written as (feature, scoring rule, model base). The taxonomy's key is the scoring rule plus the model base, so a move that cannot be stated that way cannot be classified.
- The scorer and the aggregation are separable: two moves sharing an aggregation and differing only in the scorer are one move on the diversity axis.
- Rankings are read at one fixed budget. The survey shows they do not survive a budget change.

## Procedure
1. **Write the move as a triple**
   Action: state it as `(feature, scoring rule, model base)` — e.g. `(per-token logprob of response, ratio s(A|Q)/s(A), local base model)`.
   Why: that is the survey's own classification key, and a move stated any other way cannot be placed.
   Note: if you cannot name the model base, the move is not yet specified enough to cost.
2. **Assign it to one of the four categories**
   Action: place it in exactly one.
   - **3.1 Indicators** — a set of metrics `I_1..I_n` per row, aggregated by a combination function `G`, thresholded at `tau`: `S = {x : G(x) > tau}`. Named examples: INSTRUCTMINING (length, perplexity, reward score, KNN-i, fit by least squares to observed eval loss), InstructionGPT-4, DQ (gain function `P(x) = sum_{p in S}||f(p)-f(x)||^2 - sum_{p in D\S}||f(p)-f(x)||^2`, iterative partition, one representative per partition).
   - **3.2 Trainable LLMs** — the LLM is fine-tuned or warmed up and then scores: `score_i = LLM_trainable(x_i)`. IFD, Instruction Backtranslation, NUGGETS (one-shot minus zero-shot "gold score"), DIVERSEEVOL (embeddings + k-center-greedy, applied iteratively), TEGIT, Active Instruction Tuning (prompt uncertainty from k word-deletion perturbations).
   - **3.3 Powerful external LLMs** — `S = {x : ChatGPT(score|prompt,x) > tau}`. ALPAGASUS, INSTAG, LIFT, DEITA, InstructionNode/tree-instruct, WaveCoder.
   - **3.4 Small models** — an external small model scores or embeds as one stage of a longer pipeline. MoDS (reward model -> k-center-greedy seed -> fine-tune -> necessity score), coreset (BERT embeddings -> cluster -> KCenterGreedy).
   Why: the categories differ in what they *require*, which is what makes the classification actionable.
   Note: the four families are not equally available; that is the next step, not this one.
3. **Apply the availability gate**
   Action: 3.3 requires a strong external API. 3.4 as published requires downloadable reward-model, BERT or Sentence-BERT checkpoints. Where neither is reachable, the live substitute for both is the training model's own hidden states or logprobs.
   Why: that substitution converts the move into category 3.1 or 3.2.
   Note: record it as 3.1/3.2 in the run log, not as "we ran MoDS" — the family you actually spent is the one you log.
4. **Check the aggregation separately from the scorer**
   Action: k-center-greedy appears inside DIVERSEEVOL (3.2), MoDS (3.4) and coreset (3.4); embedding-distance thresholding appears inside DEITA (3.3). Name the aggregation and check it against the log independently.
   Why: two moves that share the aggregation and differ only in the scorer are one move on the diversity axis.
   Note: if the last run was k-center-greedy over some embedding, swapping the scorer in front of it is not a new mechanism.
5. **Read Table 1's row for the family before costing it**
   Action: scalability is High (3.1) / Low (3.2) / Low (3.3) / Moderate (3.4); interpretability High / Low / Low / Moderate; selection effectiveness Variable / High / High / Medium.
   Why: the two families rated High on effectiveness are the two rated Low on scalability, which is the axis that binds on large pools.
   Note: these are the survey's qualitative judgements, not measurements.
6. **Name your evaluation paradigm**
   Action: pick one of the survey's three — *winning rate* (a GPT-4 judge compares the subset-trained model against a base LLM, `WinRate = (Num(win)-Num(lose))/Num(all) + 1`), *inner comparison* (same model, subset versus full data or versus an equal-size regular selection), *external comparison* (versus a different LLM).
   Why: most of the large margins in this literature are win-rate margins, and they are not benchmark points.
   Note: without a judge, only inner comparison is runnable, and it needs an equal-size random draw at the same budget as its control.

## Parameters to set
- **tau** — Role: the threshold in `S = {x : G(x) > tau}`. How to set: with a fixed row budget you do not set `tau`, you take the top-m by `G` and `tau` is whatever the m-th score is. Default/range: not specified by the survey. Effect: none directly; use it to check the cut is not slicing a source boundary.
- **G** — Role: how indicators combine. How to set: INSTRUCTMINING fits it by least squares against observed fine-tuning loss, which needs many fine-tunes; a rank-average or product is the cheap substitute, and the substitution should be logged. Default/range: unspecified. Effect: an unfit `G` is why 3.1 effectiveness is rated "Variable".
- **m (budget)** — Role: rows selected. How to set: fix it before ranking methods, and re-derive the ranking if it changes. Default/range: 0.5%-20% across the surveyed work. Effect: rankings are not stable across budgets — IFD peaks at 10% of Alpaca and falls at both 5% and 15%, while the survey reads AlpaGasus as improving with subset size on the same training set.

## Validation checks
- Before a run: the move must sit in a (category, aggregation) cell the run log does not already contain. Same cell, different paper = do not run.
- State which of the three evaluation paradigms you are using. A win-rate number requires a judge; an inner comparison requires an equal-size random draw at the same budget.
- After a run: re-check the ranking at your fixed budget only. Do not carry a ranking across budget changes — the survey shows the ranking moves.
- If a length or perplexity indicator is doing the work, verify it is not simply reproducing the pool's source histogram before crediting the mechanism.

## Failure modes
- **Renaming.** IFD is 3.2 with a loss-ratio scorer; other papers not in this survey classify into the same cell by its key (scoring rule plus model base). Running two of them and calling it two mechanisms burns a run.
- **Chasing the High-effectiveness families.** 3.2 and 3.3 are rated High in Table 1 and Low on scalability, which is the axis that binds on large pools.
- **Reading win rates as benchmark gains.** Win-rate deltas of 1.4-1.5 come from a GPT-4 judge on chat prompts. The absolute-benchmark rows in the same literature move by fractions of a point, and DQ at 20% loses to full-data training on MMLU by 1.8 points.
- **Assuming more selected data is safer.** IFD peaks at 10% and drops at 15% on the same pool and model.
- **Cross-method comparison inside the survey.** Its own first open challenge is that there is no unified evaluation standard, so comparing two transcribed rows is unfair by construction — the tables rank protocols as much as methods.

## Adaptation notes for instruction data selection
- Every dataset in the survey is single-source or near it (Alpaca, Dolly, P3, WizardLM). A multi-source mixture has a defect the taxonomy does not name: data that cannot help the metric at all. The survey's third open challenge — limited coverage across domains and languages — is exactly that gap, and a source-level drop is not covered by any of the four families.
- **Instruction length is a first-class indicator in family 3.1 and doubles as a source classifier.** On a heterogeneous pool, a global length or perplexity cut selects a source mixture, not a quality tier. Rank within source before crediting any 3.1 indicator. It also means a row budget is not a token budget: row selection can swing training tokens by an order of magnitude, and with it the effective LR schedule.
- **Single-turn assumption.** All four families score one `(instruction, response)` pair. With multi-turn rows you must decide explicitly whether to score the last turn or the concatenation, and the survey gives no guidance because its datasets have no multi-turn rows.
- **Stronger base models extract more from the same subset.** The survey's Result Analysis attributes IFD's jump from total WS 1.04 on Llama-7B to 1.4311 on Llama2-7B — same method, same 5% of Alpaca — to "higher learning efficiency on the subset". Expect a smaller model to get less out of a curated subset, not more.
- No family in this taxonomy has a mechanism for benchmark-targeted selection without a target set. That mechanism lives on the representation axis, outside the survey.

## Implementation notes
Applying the taxonomy costs nothing — it is reading plus one line in the run log. The cost is in what it lets you reject before you spend:
- **3.1 Indicators** — free if the indicators are length, n-gram or turn-count statistics; one cached forward pass per row if perplexity or embeddings are involved. INSTRUCTMINING's *fitting* step is far more expensive: it regresses `G` against eval loss and needs many fine-tunes.
- **3.2 Trainable LLMs** — one forward pass per row if you skip the warm-up and score with the base model; a fine-tune on top if you honour it. NUGGETS is worse: one-shot scoring costs `pool_size x |predefined tasks|` forward passes.
- **3.3 Powerful LLMs** — one external API call per row, plus availability. The nearest live substitute is the training model's own logprob score, which moves the entry to 3.2.
- **3.4 Small models** — a checkpoint download (reward model / BERT / Sentence-BERT) plus one embedding pass; substituting the training model's hidden states makes it a single pass.

## Evidence from the paper
- The survey runs **no experiment of its own** and reports no headline number. Tables 2-4 transcribe results out of the individual papers, each under its own protocol.
- Its first open challenge is that those protocols are not comparable, so cross-method rankings inside it are unfair by construction. This is the survey's own caveat about its own tables.
- The four-family scheme is the deliverable: indicators (3.1), trainable LLMs (3.2), powerful external LLMs (3.3), small models (3.4), keyed on scoring rule plus model base.
- Table 1's qualitative judgement is that the two families rated High on selection effectiveness (3.2, 3.3) are the two rated Low on scalability.
- Rankings are budget-dependent within a single pool: IFD is non-monotonic in budget on Alpaca while AlpaGasus improves with subset size on the same training set. Ranking a method at one budget does not rank it at another.
- Where the metric is an absolute benchmark rather than a GPT-4 win rate, the margins are small and not uniformly positive. On MT-Bench at a 6K budget the whole spread between random and the best per-row scorer is 0.07 points, and a free instruction-length heuristic captures 0.05 of it; a GPT-4 tree-complexity scorer came in 0.19 *below* random.
- The second open challenge is cost — "When filtering hundreds of thousands of instructions, methods using large LLMs or APIs (e.g., GPT-4) can be prohibitively expensive and slow" — and the third is limited coverage across domains and languages. The survey argues the large-pool case on cost and never measures accuracy there.

## Source paper
- **Title**: A Survey on Data Selection for LLM Instruction Tuning
- **Authors**: Bolin Zhang, Jiahao Wang, Qianlong Du, Jiajun Zhang, Zhiying Tu, Dianhui Chu
- **Year**: 2024 (v1) / 2025 (v3, received 12 April 2025)
- **Venue**: Journal of Artificial Intelligence Research, Vol. 83, Article 32, 2025
- **DOI**: 10.1613/jair.1.17625
- **arXiv ID**: 2402.05123v3
- **URL**: https://arxiv.org/abs/2402.05123
- **Paper list maintained by the authors**: https://github.com/Bolin97/awesome-instruction-selector
