# LIMA: Less Is More for Alignment

## One-line decision
Read this as a prior on *how much* instruction data an already-capable base model needs — 1,000 examples sufficed at 65B, and a 16-fold increase bought nothing — and for nothing else: LIMA contains no automatic selection criterion, its 1,000 rows were written and hand-picked by the paper's own authors, and its only evaluation is a preference judgement.

## Skill metadata
- **Skill type**: scale prior on training-set size, produced by hand curation rather than by a scoring function
- **Paper kind**: empirical-study (a hypothesis, a hand-built dataset as its instrument, and three ablations)
- **Actionability**: low as a method — the curation is human authorship and human preference judging; the budget conclusion is free to adopt
- **Evidence quality**: full_paper

## Goal
Test the Superficial Alignment Hypothesis — that a model's knowledge is learned almost entirely in pretraining and alignment only teaches which format to answer in — by fine-tuning a 65B base model on **1,000** carefully curated prompt-response pairs, with no RLHF and no preference modelling, and comparing it head-to-head against RLHF'd products.

## Problem signature
- Modality: single-turn (prompt, response) pairs. Zero dialogue examples in the main set.
- Data state: **no pool.** The training set is constructed, not selected. 750 rows are mined from three public forums under hand-written heuristics; 250 are written by the authors from scratch.
- Scale regime: training set 1,000 rows, ~750,000 tokens total; test 300 prompts, dev 50. The only computable selection ratios are per-source — 200 wikiHow articles drawn from more than 240,000 (0.083%), and 400 Stack Exchange answers drawn from 174 exchanges.
- Model sizes tested: LLaMa 65B for the main result, LLaMa 7B for the §5 ablations. Nothing smaller appears anywhere, and the size trend runs *against* small-model thrift — footnote 5 reports the 7B model needed at least 2,000 examples for stability where 1,000 sufficed at 65B.
- Evaluation: crowd-worker and GPT-4 pairwise preference, plus a ChatGPT 1–6 helpfulness Likert in the ablations. **No closed-form benchmark is reported anywhere in the paper.**
- Model requirement: a strong pretrained base, **human annotators** for evaluation, and human authors for the data.

## Use when
- You are deciding how large a training budget to defend and want the strongest published evidence that a small one can suffice.
- You want a named prior for holding near an incumbent budget: the paper's own quantity ablation found a plateau, so "more rows" is not a default improvement.
- You are choosing a checkpoint. Appendix B is the transferable operational finding: held-out perplexity on 2,000 Stack Exchange examples **anti**correlated with generation quality — "as perplexity rises with more training steps ... so does the quality of generations increase". They abandoned perplexity-based selection and hand-picked checkpoints between epochs 5 and 10 on a 50-example dev set.

## Do not use when
- You need a selection criterion. There is not one in this paper. The nearest thing is a list of Stack-Exchange-specific string heuristics, applied to one source, never ablated individually.
- You need evidence at small model scale. The smallest model anywhere in the paper is 7B, and its footnote runs against small-model data thrift.
- You are scored on closed-form benchmarks; every number in the paper is a preference rate or a Likert average. Or your action space forbids writing or editing rows — a quarter of LIMA's training set was authored from scratch and 50 more were hand-edited.

## Required inputs
- **base model**: LLaMa 65B (LLaMA-1). Ablations use LLaMa 7B.
- **human authors**: two disjoint groups of the paper's authors, Group A and Group B, 250 prompts each.
- **human annotators**: crowd workers for the 300-prompt preference study, plus authors for agreement measurement.
- **an LLM judge**: GPT-4 for the parallel preference annotation; ChatGPT (GPT-3.5-Turbo) for the §5 ablations on a 1–6 helpfulness Likert scale (template in Appendix D).
- **source corpora**: Stack Exchange, wikiHow, the Pushshift Reddit Dataset, Super-Natural Instructions.

## Optional inputs
- **dialogue chains**: 30 multi-turn chains — 10 authored, 20 edited Stack Exchange comment chains — added only if multi-turn ability is wanted.
- **format-constraint examples**: Appendix E adds 6 such rows; they changed whether structural requirements could be satisfied at all.
- **a parallel LLM judge**: GPT-4 was run alongside the crowd workers on identical instructions, and the two were measured for agreement.

## Outputs
- A ~1,000-row training set whose responses share one uniform assistant style over deliberately diverse prompts.
- A hand-picked checkpoint, taken between epochs 5 and 10 on a 50-example dev set.
- A pairwise preference rate against comparison models. No closed-form score is produced.

## Assumptions and prerequisites
- The base model already holds the knowledge and alignment only surfaces it. The weaker the base, the less that premise holds.
- Stylistic uniformity of *outputs* against diversity of *inputs* is the design variable, not row count.
- Held-out perplexity is not a valid checkpoint criterion here; a hand-judged dev set is what the authors fell back to. Human authorship and human preference annotation must both be available and affordable.

## Procedure
1. **Mine Stack Exchange under string heuristics**
   Action: Split 179 exchanges into 75 STEM and 99 other, discarding 5 niche ones. Sample 200 Q&A from each set at **temperature τ = 3** over exchanges. Within an exchange take the highest-scoring questions that are self-contained in the title, and the top answer if its score is at least 10. Then drop answers shorter than 1,200 characters, longer than 4,096, written in the first person, or referencing other answers ("as mentioned", "stack exchange"). Strip links, images and HTML, retaining code blocks and lists.
   Why: These rules select for one uniform assistant register, which is the paper's stated central design variable.
   Note: The τ = 3 sampling is there to flatten the domain distribution, not to score rows. The filter bundle was never ablated item by item.
2. **Mine wikiHow**
   Action: Draw 200 articles from more than 240,000 by sampling a category first (of 19) then an article. Title becomes the prompt, body the response; "This article..." is rewritten to "The following answer...".
   Why: Adds a second high-quality source with a homogeneous "how to" prompt style.
   Note: This source is the homogeneous arm of the diversity ablation, and the rewrite step already puts it outside a select-only action space.
3. **Hand-pick Reddit**
   Action: Take 150 r/WritingPrompts premises with high-quality responses for training, and 70 self-contained r/AskReddit prompts for *test only*.
   Why: r/AskReddit is excluded from training because "the top answers are not necessarily reliable".
   Note: Manual selection; there is no criterion to port.
4. **Author and hand-edit the remaining rows**
   Action: Group A writes 200 prompts *and their answers* in one uniform tone — "many prompts will be answered with some acknowledgment of the question followed by the answer itself"; 13 carry some degree of toxicity or malevolence and are given written partial or full refusals. Add one random example from each of 50 Super-Natural Instructions NLG tasks, "slightly edited ... to conform with the style of our 200 manual examples".
   Why: Authored and restyled rows are the only way to guarantee the stylistic uniformity the hypothesis rests on.
   Note: These steps synthesise and edit rows rather than select them, and are outside the action space of any select-only pipeline. Unedited Super-NI rows were not tested.
5. **Train**
   Action: LLaMa 65B, **15 epochs**, AdamW β1 = 0.9, β2 = 0.95, weight decay 0.1, no warmup, lr 1e-5 decaying linearly to 1e-6, batch 32 (64 for smaller models), texts trimmed at 2,048 tokens. Residual dropout ramps 0.0 at the bottom layer to 0.3 at the last (0.2 for smaller models). A special end-of-turn token is introduced rather than reusing EOS.
   Why: 15 epochs on 1,000 rows is what makes so small a set move a 65B model at all.
   Note: The dropout ramp and the separate EOT token are unusual and are stated without ablation.
6. **Select the checkpoint by hand**
   Action: Take a checkpoint from epochs 5–10, judged on 50 dev examples.
   Why: Perplexity pointed the wrong way (Appendix B), so the authors abandoned it.
   Note: If you add any validation-loss criterion, check its sign against your actual metric before trusting it.
7. **Evaluate by preference**
   Action: 300 test prompts, one response each, nucleus sampling p = 0.9, τ = 0.7, repetition penalty 1.2, max 2,048 tokens. Annotators pick "A significantly better" / "B significantly better" / "neither"; GPT-4 is given identical instructions in parallel.
   Why: The claim is about response quality against RLHF'd products, which no closed-form benchmark measures.
   Note: One generation per model per prompt, so a single unlucky sample can decide a comparison.

## Parameters to set
- **training set size** — Role: the paper's headline quantity. How to set: hold small unless stability suffers. Default/range: 1,000 exactly, 1,030 with dialogue; at least 2,000 at 7B for stability. Effect: increasing it plateaued over a 16-fold sweep.
- **epochs** — Role: how hard to fit a tiny set. How to set: overtrain, then pick a checkpoint back from the end. Default/range: 15 epochs, checkpoint taken from 5–10. Effect: too early and the style has not transferred; the authors report quality still rising as perplexity worsens.
- **response length window and answer score floor** — Role: register and quality filters on mined answers. How to set: character bounds on the response, plus a vote threshold on the source answer. Default/range: 1,200–4,096 characters and at least 10 upvotes, on Stack Exchange only. Effect: the window is a composition change as much as a quality filter, removing short sources wholesale; the score floor is unavailable on pools carrying no popularity signal and has no scored substitute here.
- **source sampling temperature** — Role: flattening prior on source composition. How to set: sample sources at a temperature above 1 before sampling rows. Default/range: τ = 3, "to get a more uniform sample of the different domains". Effect: the one design choice here with a direct analogue in source-mixture reallocation.
- **stylistic uniformity of responses** — Role: the paper's stated central design variable. How to set: enforce one assistant register across every source. Default/range: applied to all 1,000 rows; never ablated on its own. Effect: unmeasurable offline — there is no scorer for it in this paper.

## Validation checks
- **Never select a checkpoint by held-out loss on this kind of data.** Appendix B measured the anticorrelation on 2,000 Stack Exchange examples and the authors abandoned perplexity for manual selection. Check the sign of any loss-based criterion against your real metric first.
- **If a budget-size claim is made, test it as a curve, not a point.** The 16-fold plateau is a shape, and a budget sweep is the cheapest such shape available.
- **Do not read "1,000 examples suffice" as "more is too many."** The plateau was measured upward from a small base at 7B; nothing here says a larger set hurts.
- **Watch the small-model correction**, and log the source histogram and token count whenever a length window or a sampling temperature is imported — footnote 5 is the only sub-65B data point and it says the smaller model wanted *more* rows, while both filters change composition as a side effect.

## Failure modes
- **Confounded diversity arm, by the authors' own admission.** Stack Exchange vs wikiHow varies source, topic distribution, response length and prompt style at once. It is labelled a diversity result; it is a source result. The paper concedes "there may be other conflating factors when sampling data from two different sources."
- **Three of the four §5 magnitudes are unrecoverable.** Only the quality gap has a number; the diversity gap is "significantly higher" and the quantity curve "plateaus". Do not let a prose adjective become a quantitative prior.
- **Judge-and-author overlap, and one sample per prompt.** Test prompts were written by the same author group as the training prompts — footnote 1 concedes "significant contact between the groups ... which resulted in certain shared priors that can be observed in the data" — and each model answers each prompt once, so "an unlucky sample during decoding or an adversarial prompt can often lead to a weak response". A cross-reference error compounds this: §5's Diversity and Quality paragraphs both point at Figure 6, but their arms are in Figure 5.
- **The quantity plateau carries a ceiling.** It was measured from a quality-filtered *single-source* pool at 7B, judged by an LLM on a Likert scale, and says nothing about what happens as the pool you select *from* grows.
- **The stated limitation is scalability.** §7: "the mental effort in constructing such examples is significant and difficult to scale up." That is the sentence that closes this method for automatic selection.

## Adaptation notes for instruction data selection
- **Do not try to reproduce LIMA.** Carry the prior and the two cheap heuristics; spend iteration on a mechanism that has a criterion.
- **The prior, stated at the right strength.** A capable base model can be aligned with very little data, and adding more of the same data plateaus. It does **not** license any claim about *which* rows.
- **Portable and cheap: response-style filters.** Drop first-person responses, drop responses that reference other answers, drop responses outside a length window, strip markup while keeping code and lists. These are computable from the text alone with no model. They were never ablated individually and only the bundle carries a number.
- **Portable and cheap: flatten the source distribution.** Sampling sources at τ = 3 explicitly for domain uniformity is published precedent for source-mixture reallocation. Note that the length window is a source filter as much as a quality filter — on a mixture whose sources differ several-fold in median length it imports a composition change, so log the source histogram and token count if it is used at all.
- **The uniform-response-style objective has no offline scorer.** The nearest cheap proxies — response length variance, markdown-structure presence, first-person rate, system-prompt presence — are all computable without a model, but **no number in this paper attaches to any of them.**
- **The multi-turn result is an analogy, not a transfer.** A tiny targeted slice moved a targeted capability sharply at 65B. Read it as a hypothesis that a small quota aimed at one capability can be worth more than its share, and note that its support here is analogical rather than measured.

## Implementation notes
- **The mining filters cost nothing.** Character-length window, first-person detection, cross-reference phrase matching and HTML stripping are string operations over raw text — no model, no GPU, and they scale linearly in rows.
- **The training schedule is a fixed cost, not a selection cost.** 15 epochs over 1,000 rows is on the order of 15,000 example-updates; the scaling rule is epochs × rows, so a larger set at fewer epochs sits in the same place on that axis.
- **Everything the paper measures costs a preference study**: 300 prompts × 5 comparison models × crowd annotation, plus a parallel LLM judge, with no offline substitute and no benchmark number to fall back on. Checkpoint selection likewise costs generations rather than a loss pass — budget for decoding a dev set at every candidate epoch.

## Evidence from the paper
- A 65B base fine-tuned on 1,000 hand-curated rows, with no RLHF, was equal-or-preferred by crowd annotators against DaVinci003 65% of the time, Bard 58%, Claude 46% and GPT-4 43% — the paper's headline result and the whole of its case.
- The quantity ablation is the transferable finding: over an up-to-**16-fold** increase in training data drawn from a quality-filtered single source, "performance ... plateaus", and "doubling the training set does not improve response quality". No absolute values and no starting size are given.
- The quality ablation is the only §5 arm with a recoverable magnitude: filtered versus unfiltered Stack Exchange at matched size gave "a significant 0.5 point difference" on a 1–6 Likert scale.
- The diversity ablation favoured the heterogeneous source, but only as "significantly higher performance" with no magnitude, and with a source confound the authors flag themselves. Their own summary: "the scaling laws of alignment are not necessarily subject to quantity alone, but rather a function of prompt diversity while maintaining high quality responses."
- Tiny targeted additions moved targeted capabilities out of proportion to their size: 30 dialogue chains took excellent multi-turn responses from 45.2% to 76.1%, and 6 format-constraint examples changed whether structural requirements could be satisfied at all.
- Against closed-form benchmarks the picture is different, and it comes from elsewhere: an independent reproduction on a smaller backbone put the 1,000-row set slightly *below* a 10K random draw on an Open-LLM-Leaderboard average — ahead on MMLU, well behind on TruthfulQA. No such measurement exists inside this paper.

## Source paper
- **Title**: LIMA: Less Is More for Alignment
- **Year**: 2023 (v1 2023-05-18; no later version on arXiv)
- **Venue**: not stated on the arXiv abs page
- **Paper ID**: arxiv-2305.11206v1
- **URL**: https://arxiv.org/abs/2305.11206
- **Full text read**: https://arxiv.org/html/2305.11206v1 (Figures 1, 2, 3, 5, 6, 7 and 9 are rendered images with empty alt text; every value from them is unrecoverable, and only prose-stated numbers are quoted above.)
- **Data**: the LIMA dataset was released publicly by the authors after the paper.
