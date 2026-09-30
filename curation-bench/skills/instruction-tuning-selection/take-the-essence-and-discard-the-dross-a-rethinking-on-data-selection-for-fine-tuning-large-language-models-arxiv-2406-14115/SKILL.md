# Take the essence and discard the dross: A Rethinking on Data Selection for Fine-Tuning Large Language Models

## One-line decision
Read this to size a real gain — the GPT-4 win-rate ratio across all twelve compared methods spans 1.284–1.747, while for the eight of them that also report absolute benchmark scores the benchmark ratio spans 0.949–1.067 — and to gate out any move costing more than one trained model; it proposes no algorithm of its own.

## Skill metadata
- **Skill type**: scale-prior — a three-stage taxonomy, a feasibility gate, and a metric for sizing published gains before spending a run
- **Paper kind**: empirical-study — a comparative meta-analysis of twelve methods plus one new backbone experiment. The negative findings are aggregated from the original papers' reported numbers and four PIR values are regression-imputed, so `negative-result` would overclaim what these authors ran.
- **Actionability**: high
- **Evidence quality**: full_paper

## Goal
Decompose any selection method into three stages, cost it with the paper's feasibility columns, and score it with a metric that survives the move from a GPT-4 judge to absolute benchmarks.

## Problem signature
- Modality: single-turn text instruction pairs; multi-turn selection is named as an open challenge, i.e. no method surveyed handles it.
- Data state: unlabelled pool; quality labels must be manufactured by the selector.
- Scale regime studied: candidate datasets **3,439–306,044 rows**, selected fractions (SDF) **0.02–0.173**. Unified comparison setting: LLaMA-2 7B/13B on Alpaca (52,002 rows); methods not evaluated on Alpaca were regression-scaled onto it.
- Model regime: fine-tuned backbones are LLaMA-1 7B/13B/30B, LLaMA-2 7B/13B, LLaMA-3 8B, Mistral-7B, Vicuna-7B, MiniGPT-4 — **the smallest fine-tuned model anywhere in the paper is 7B**. Small models appear only as *scorers*: GPT-2 for Superfiltering, and a Sentence-BERT for CaR and SHED (given as 135M in §3.2.1 and 355M in A.4.1 — the paper is inconsistent with itself).
- Evaluation: a GPT-4 win rate (MT-Bench, AlpacaEval) reported alongside absolute benchmark suites that differ per method (MMLU, DROP, HumanEval, BBH, TYDIQA, GSM). No single benchmark set is shared across all twelve.
- Pool growth: no measured curve exists. Property 1 *assumes* PIR-vs-SDF is "a log-like curve, which is increasing, concave down, and approaching linear after an initial increase"; Property 2 assumes a better method's curve is steeper everywhere; the plotted curves "are represented with dashed lines to show that they are not ground-truth curves but rather extrapolations".

## Use when
- You are about to declare a selection method a win and need to know what size of win the literature actually supports on absolute benchmarks.
- You need a hard, cheap affordability gate before designing an iteration.
- You are choosing between a cheap scorer and an expensive one and want the published efficiency-versus-feasibility trade curve.

## Do not use when
- You want a method. This paper implements nothing new except a re-run of AlpaGasus and IFD on LLaMA-3 8B.
- You want a defensible cross-method ranking. Four of its twelve efficiency values are regression-imputed and its efficiency curves are, in the authors' own words, "not ground-truth curves but rather extrapolations".

## Required inputs
- **candidate_move**: the method you intend to run, decomposable into the three stages below.
- **counterpart model**: the `Y` in the PIR ratio. The paper's is a BaseLine Model trained on the *full* candidate set; where that is unaffordable, an equal-budget random draw stands in — but see Adaptation notes, because the substitution changes what PIR means.

## Optional inputs
- **the paper's feasibility columns** for the method under consideration — judge-free, number of trained LLMs, model-free, dataset-free — if it is one of the twelve it tabulates.
- **a second backbone**, if you want to reproduce the transfer check that cost the top-ranked method 13.5% of its measured gain.
- **group or source labels**, to report what a global score cut does to pool composition; the framework itself has no slot for that.

## Outputs
- **a (stage-1, stage-2 branch, stage-3 metric) triple** describing the move — also the deduplication key for runs.
- **a go/no-go from the feasibility gate**, reached before any compute is spent.
- **a PIR per benchmark and as a mean**, comparable against the published 0.949–1.067 band.

## Assumptions and prerequisites
- PIR is a ratio against a counterpart model, so a counterpart must exist and be named. Every PIR in the paper uses a full-data or external counterpart.
- Substituting a different counterpart keeps the formula but breaks comparability with the published values.
- The cross-method ranking rests on an assumed curve shape plus regression-imputed points, so the band and the gate carry more weight than the ordering.

## Procedure
1. **Decompose the move into the three stages**
   Action: Write the method as a triple — *feature extraction* (human-designed features, model-oriented features such as randomly projected LoRA gradients, or raw text), *criteria design* (where the quality label comes from), *selector evaluation* (candidate dataset, counterpart model, metric).
   Why: Two runs that share all three are one experiment, and the taxonomy is what makes that visible before you spend the second one.
   Note: Criteria design has three branches and is the stage that sets the cost. *Internal information*, from the candidate data plus the model itself: IFD (`s(A|Q)/s(A)` after a warm-up fine-tune), Superfiltering (the same ratio from GPT-2, exploiting IFD/perplexity consistency across model sizes), SelectIT (token-, sentence- and model-level uncertainty). *External → model preference*, a discrete label: AlpaGasus (a judge scores each sample), InsTag (judge intention tags, then complexity-first diversity-aware sampling), DEITA (two scorers trained on Evol-Instruct data), CaR (a trained Sentence-BERT scorer, cluster-and-rank). *External → sample influence*, a continuous label: Instruction-Mining and InstructionGPT-4 (fit a predictor of fine-tuned inference loss, then BLENDSEARCH for the dataset size), SHED (K-means over Sentence-BERT embeddings, Shapley value per cluster), Nuggets (one-shot minus zero-shot conditional loss on a predefined task set), MoDS (external scoring → seed fine-tune → necessity score), LESS (gradient similarity to a few-shot validation set).
2. **Gate on feasibility before designing anything**
   Action: Reject in this order — is it judge-free? how many LLMs does it train? is it model-free and dataset-free? Each rejection is free and saves an iteration.
   Why: The paper's central claim is that targeting is bought with feasibility, so the gate is where most candidate moves actually die.
   Note: Trained-LLM counts as tabulated: 0 for AlpaGasus, SelectIT, Nuggets, CaR and InsTag; 1 for IFD, Superfiltering, LESS and MoDS; 2 for DEITA; 30 for InstructionGPT-4, with the text stating Instruction-Mining fine-tunes **129** and SHED **500**.
3. **Fix the metric before you run**
   Action: Compute PIR on your benchmarks as the paper defines it, `PIR = (1/n) · Σ_i X_i/Y_i`, with `X` the selected model and `Y` the counterpart under the same setting.
   Why: The choice of metric decides the answer here more than the method does.
   Note: **Refuse win-rate reasoning where no judge is available** — the paper's own table shows the two metrics disagreeing by roughly a factor of five in effect size.
4. **Compare your selected fraction to the measured range**
   Action: Place your SDF against the compared methods' 0.02 (MoDS) to 0.173 (AlpaGasus), with IFD at 0.050.
   Why: Below 0.02 there is no measured point at all; the paper reaches that region only by extrapolating a curve it assumes to be log-like and concave-down.
   Note: That extrapolated region is exactly where its PIR estimates are weakest, and where the cross-method ordering is least defensible.
5. **Prefer the internal-information branch when the gate is tight**
   Action: It is the only branch that is simultaneously judge-free and at most one trained model — per-token loss, perplexity, the IFD ratio and SelectIT's token- and sentence-level uncertainties all come from cached forward passes of a model you already have.
   Why: Everything else needs either an external endpoint or several fine-tunes, and the gate kills both.
   Note: SelectIT's model-level uncertainty term needs several models, so only the two-level variant survives the gate.
6. **Log the decision as the triple**
   Action: Record (stage-1, stage-2 branch, stage-3 metric) in the run log alongside the counterpart used.
   Why: It makes duplicate experiments visible and makes the PIR interpretable later.
   Note: If a comparison leans on one of the imputed PIR values, record that the number was imputed rather than measured.

## Parameters to set
- **SDF (selected data fraction)** — Role: budget as a fraction of the pool. How to set: usually fixed by the task rather than chosen. Default/range: compared methods sit at 0.02–0.173, IFD at 0.050. Effect: below 0.02 you are outside every measured point, in the extrapolated region where the paper's own estimates are least reliable.
- **PIR target** — Role: the decision threshold. How to set: from the published band. Default/range: the benchmark-column PIRs of the eight methods reporting one are 0.949, 0.985, 0.991, 1.000, 1.005, 1.010, 1.015, 1.067. Effect: a benchmark mean inside roughly **0.95–1.07** of the control is inside the band where the entire published field sits, and is not evidence that your mechanism worked.
- **number of trained LLMs** — Role: the affordability gate. How to set: pick the number your run budget can actually pay for. Default/range: methods span 0 to 500. Effect: a gate of 1 admits IFD/Superfiltering/LESS/MoDS-style warm-ups and rejects DEITA (2), InstructionGPT-4 (30), Instruction-Mining (129) and SHED (500).
- **counterpart model** — Role: the `Y` in PIR. How to set: state it explicitly; it is the single largest source of incomparability across papers. Default/range: a full-data model, or an external model, in every published cell. Effect: any other counterpart makes the resulting PIR non-comparable to the published numbers even though the formula matches.

## Validation checks
- Report PIR against an equal-budget random control, per benchmark and as a mean. A mean inside ~0.95–1.07 is inside the published field's entire range; do not spend a second iteration defending it.
- Check per-benchmark signs, not just the mean. Challenge 3 predicts mathematics and reasoning move least; if the whole gain sits on one benchmark, say which.
- Before reusing a cached score after a base-model or LoRA-config change, check the model-free/dataset-free flags — IFD, Superfiltering, LESS and DEITA are neither, so their cached scores go stale.
- Count trained LLMs before starting, not after.
- If a comparison leans on one of the parenthesised PIRs (LESS, Instruction-Mining, SHED, SelectIT), state that the number was imputed by regression rather than measured.

## Failure modes
- **Importing win-rate-sized expectations.** The commonest error this paper exposes: a method that reads "+40%" in the literature is +1% on benchmarks, and the best benchmark PIR anyone reached is 1.067.
- **Sliding down the efficiency curve.** Below SDF 0.02 the curve is extrapolation with no data behind it, yet that is where aggressive budgets land.
- **Buying targeting with feasibility.** The paper's central claim is a trade: "methods emphasizing more targeted quality measurement achieve higher efficiency but at the cost of feasibility." Where feasibility is the binding constraint, the trade runs the wrong way.
- **Trusting the ranking.** Four of twelve PIRs imputed, curves extrapolated, one self-contradicting table caption. Use the *band* (0.949–1.067) and the *gate* (a trained-LLM budget); do not use the ordering.

## Adaptation notes for instruction data selection
- **The unified setting is one source, one generator, single-turn, 52,002 rows.** A heterogeneous multi-source mixture breaks stage 2 of the framework, which asks "how good is this row" and never "can this row move the metric" — so whatever share of the pool the evaluation does not score stays invisible to every method surveyed.
- **Internal-information scores are confounded with source on a heterogeneous pool.** IFD and perplexity are length-sensitive, and per-source median lengths on a real instruction mixture differ by an order of magnitude. A single global score cut will mostly re-draw the source histogram. Rank within source, then allocate across sources, and report both the cut and the resulting shares — a single-source candidate dataset gave the paper no reason to discuss this.
- **Row budget is not token budget.** Two equal-row selections can differ by an order of magnitude in training tokens, changing the effective LR schedule and wall-clock; a PIR comparison across two such selections is not a clean test of the selector.
- **Multi-turn is unhandled by construction.** Challenge 4 lands directly, and IFD's `s(A|Q)/s(A)` is defined for a single `(Q,A)`. Choose last-turn or concatenated scoring, apply it uniformly, and log which.
- **The counterpart model has to change when training on the full pool is impossible**, and that changes the measurement. An equal-budget random draw is a *harder* baseline than a full-data model in the large-pool regime, so a PIR computed against it should never be compared numerically to the published values.
- **Expect the gains where the paper says they land.** Challenge 3: "While there are notable gains in tasks like writing and role-playing, improvements in mathematics and reasoning are often marginal." A benchmark suite weighted toward mathematics, reasoning and knowledge is the unfavourable case for every method here.

## Implementation notes
- **Applying the framework itself costs nothing** — reading, plus three lines in a run log.
- **Judge-based methods cost one external call per row or per seed** (AlpaGasus, InsTag, DEITA, InstructionGPT-4, Instruction-Mining) and are unavailable without an endpoint. Substituting a local model does not preserve them; it converts them into internal-information methods, which is a different method with different evidence.
- **The trained-LLM count is the dominant term in every remaining budget.** At any realistic per-fine-tune cost, the 30/129/500-fine-tune methods are hundreds of hours; the 1-fine-tune methods cost one run; the 0-fine-tune methods cost only forward passes.
- **The cheap branch is one cacheable forward pass per row.** IFD and Superfiltering are a single pass if the warm-up is skipped and two phases if it is honoured, and SelectIT's token- and sentence-level uncertainties come out of the same cached pass. Time a small sample and extrapolate before committing to the full sweep.
- **Two cost shapes to watch.** Nuggets multiplies the pool by a predefined task set — `|pool| × |task set|` forward passes, not `|pool|`. LESS adds a LoRA warm-up plus per-example projected gradients *and* requires a target validation set the task may not supply.
- **Cache invalidation is itself a cost.** IFD, Superfiltering, LESS and DEITA are neither model-free nor dataset-free, so any base-model or pool change invalidates their stored scores; AlpaGasus, SelectIT, Nuggets, CaR and InsTag are both, and their scores survive.

## Evidence from the paper
- **Win rate and benchmark score are not the same measurement.** Same methods, same comparison: win-rate PIRs span 1.284–1.747 while benchmark PIRs span 0.949–1.067. The largest *benchmark* gain anyone in the comparison achieved is **+6.7%** (SelectIT), while the most-cited method in the field **lost 5.1%** on its benchmark suite even as a GPT-4 judge scored it **+28.4%**.
- **Two outright failures sit inside that spread.** DEITA's benchmark PIR against external models is exactly **1.000** — no measured improvement at all — against a win rate of 1.426. Instruction-Mining's *win rate* against other models is **0.212**, after 129 fine-tunes.
- **The most efficient method is the least transferable.** IFD's PIR falls **1.747 → 1.512** moving from LLaMA-2-7B to LLaMA-3-8B at a fixed selected fraction, while AlpaGasus moves 1.284 → 1.287. A single same-family backbone change cost the top-ranked method 13.5% of its measured gain.
- **More targeted does not monotonically mean better.** "Despite its tailored approach, LESS underperforms IFD due to the added complexity and noise introduced by external datasets." The stated efficiency order is IFD best, then LESS > Superfiltering > Nuggets > InsTag > DEITA, with AlpaGasus last.
- **Gains concentrate in open-ended tasks.** Challenge 3: "While there are notable gains in tasks like writing and role-playing, improvements in mathematics and reasoning are often marginal."
- **Multi-turn selection is unsolved.** Challenge 4: "data selection methods for multi-turn and multi-model scenarios are still underdeveloped."
- **The paper's own numbers carry a reproducibility flag.** Four of twelve efficiency values are regression-imputed, the efficiency curves are "not ground-truth curves but rather extrapolations", and one table caption contradicts its own cells — "The value 1.287 (0.173) means the PIR of the AlpaGasus method is 1.512 with an SDF of 0.173". Treat the derived quantities as indicative, not exact.

## Source paper
- **Title**: Take the essence and discard the dross: A Rethinking on Data Selection for Fine-Tuning Large Language Models
- **Authors**: Ziche Liu, Rui Ke, Yajiao Liu, Feng Jiang (corresponding), Haizhou Li
- **Year**: 2024 (v1) / 2025 (v2)
- **Venue**: NAACL 2025 main conference
- **arXiv ID**: 2406.14115v2
- **URL**: https://arxiv.org/abs/2406.14115
- **Code**: https://github.com/tREeFrOGcoder/TEDD-Ranker (network-gated; not reachable from the container)
