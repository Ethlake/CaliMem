# #InsTag: Instruction Tagging for Analyzing Supervised Fine-tuning of Large Language Models

## One-line decision
Use this skill for Algorithm 1 — a complexity-first greedy tag cover that runs on *any* multi-label tag assignment and costs a sort plus a streaming set-union — and for the paper's own finding that a random subset already hit 71.9% tag coverage; do not budget a run for the tagger itself unless you can afford one generative call per row, and do not expect the diversity half to have headroom.

## Skill metadata
- **Skill type**: open-set instruction tagging, feeding a complexity-first greedy set-cover selector
- **Paper kind**: operational-method
- **Actionability**: mixed — the tagger needs an API or a downloaded checkpoint plus generation over the whole pool; the selection algorithm downstream of any multi-label assignment is nearly free
- **Evidence quality**: full_paper

## Goal
Turn "diversity" and "complexity" into two computable scalars by tagging every instruction with an open set of fine-grained intention tags, then select a small subset that maximises tags-per-query subject to covering the whole tag vocabulary.

## Problem signature
- Modality: the **user query only**. Responses are never tagged and never scored. This is a query-side method and it says nothing about response quality.
- Data state: a heterogeneous pool of instruction data with no category labels. Multi-turn sessions are tagged **per query**, separately.
- Model requirement: ChatGPT for tagging, or the distilled 7B tagger; a 13B LLaMA/LLaMA-2 for the SFT experiments.
- Scale regime: selection pool **306,044** rows pooled from four datasets, budget **6,000** — a **1.96%** ratio. Neither the budget nor the pool size is varied anywhere in the selection experiments.
- Models tested: **LLaMA-13B and LLaMA-2-13B**, 5 epochs, batch 128, lr 2e-5, Vicuna-style template. Nothing smaller than 13B is fine-tuned; the 7B model in the paper is the *tagger*, not the student.
- Metric: **MT-Bench only** (0–10, GPT-4 judge, averaged over three judgment rounds with the standard deviation reported). There is no closed-form benchmark of any kind in this paper — no MMLU-, GSM8K-, MATH-, BBH-, TruthfulQA- or IFEval-shaped measurement anywhere.
- Tag vocabulary: normalization over 17 open-source SFT datasets yields **6,587** tags (reported as 6.6K in the abstract); the four-dataset selection pool carries **6,398** tags at **4.48** tags/query.
- **English only.** The authors state the analysis "mainly focused on English" and that claims "may not be directly extended to multi-lingual scenarios".
- **Pool growth is not swept.** The paper reports a cross-dataset *correlation* — "the larger size, the more diverse" and "the larger size, the more complex" over 17 corpora of differing sizes — which is an observation about existing datasets, not an experiment on selection at varying pool size.

## Use when
- You can tag every candidate row: API access, or a downloaded tagger checkpoint plus the GPU time to generate over the pool.
- Your pool is genuinely multi-domain and you suspect a random draw under-covers some intentions.
- Your target is open-ended chat quality. Every downstream result in this paper is MT-Bench.

## Do not use when
- You have no tagger — no API access and no downloadable checkpoint. Nothing else in the method substitutes for step 1.
- Your tag vocabulary would be coarse. The paper's diversity curve plateaus from 50% to 90% coverage and a random subset already sat at 71.9%; a small vocabulary means diversity is saturated before you start.
- You need math or code capability specifically. Figure 2a places MATH, GSM8K, DMCC, MBPP and DrRepair at **low diversity and relatively high complexity** — a complexity-first selector is biased toward exactly those, and the diversity term will not counterbalance it.

## Required inputs
- **queries**: the user-side text of each sample, one tagging call per query.
- **tagger**: ChatGPT via API in the paper's own pipeline.
- **normalization stack**: NLTK (stemming), PhraseBERT (phrase embeddings), DBSCAN, FP-Growth.
- **N**: target subset size.

## Optional inputs
- **a distilled local tagger** in place of the API — the paper ships one, at a measurable accuracy cost (`## Implementation notes`).
- **an existing categorical field** such as provenance, useful as a *balance constraint* layered on top of the selection but useless as a tag vocabulary (`## Adaptation notes`).
- **a frozen vocabulary** carried across runs, without which coverage numbers are not comparable.

## Outputs
- **per-query tag sets**, each tag carrying a one-line explanation — that explanation is what makes an audit of tag quality possible afterwards.
- **two dataset-level scalars**: complexity (mean tags per query) and diversity (unique tag coverage rate against the vocabulary).
- **the selected subset** of `N` queries, structured as a stack of complete tag covers, each internally ordered by descending complexity.

## Assumptions and prerequisites
- Coverage is meaningful only relative to one fixed vocabulary. Refit the vocabulary and the numbers stop being comparable — the paper's own vocabulary differs between its 17-dataset analysis and its 4-dataset selection pool.
- Tag recall is incomplete: the tagger does not surface every applicable tag and normalization deletes more. Complexity is therefore a noisy integer, not a clean measurement.
- The algorithm presumes a vocabulary large relative to the budget. Each outer pass adds at most `|V|` rows, so `N` needs at least `ceil(N/|V|)` passes; with a small vocabulary the method degenerates into "take the highest-complexity rows, round-robin".

## Procedure
1. **Open-set tag every query**
   Action: Prompt with few-shot examples to fix the format; no predefined ontology is given. The prompt (Table 4, verbatim): "You are a tagging system that provides useful tags for instruction intentions to distinguish instructions for a helpful AI assistant. Below is an instruction: `[begin] {instruction} [end]` Please provide coarse-grained tags, such as 'Spelling and Grammar Check' and 'Cosplay', to identify main intentions of above instruction. Your answer should be a list including titles of tags and a brief explanation of each tag. Your response have to strictly follow this JSON format: `[{"tag": str, "explanation": str}]`. Please response in English."
   Why: An open set lets the vocabulary follow the data instead of forcing it into a fixed taxonomy.
   Note: The per-tag `explanation` is required so tag quality can be audited afterwards — the authors ran exactly such an audit. This is the one step with no cheap substitute.
2. **Normalize the raw tag set, in this order**
   Action: **Frequency filtering** at `α = 20` (drop tags appearing fewer than 20 times) → **8,541** tags; **rule aggregation** (lowercase, special characters to spaces, NLTK stemming) → **7,157**; **semantic aggregation** (PhraseBERT embeddings + DBSCAN at minimum semantic similarity **0.05**) → **6,587**; **association aggregation** (FP-Growth at minimum support **40**, minimum confidence **99%**, yielding **1,772** rules that merge co-occurring groups such as `(mathematics, math problem) → mathematics`).
   Why: Open-set tagging produces a long tail of near-synonyms; without normalization "coverage" counts spelling variants.
   Note: The raw unique count is reported inconsistently — §3.2 says "over 100 thousand", §3.1 says "larger than 12 thousand". Both are recorded here rather than picking one.
3. **Define the two derived quantities**
   Action: **Complexity** = the average tag count over the queries in a dataset. **Diversity** = unique tag coverage rate, `|unique tags present| / |vocabulary|`.
   Why: These are the only two things the rest of the paper measures or optimises.
   Note: Both are vocabulary-relative. Neither is comparable across two different normalization runs.
4. **Build the selection pool**
   Action: Pool the datasets with the highest cross-dataset tag recall and the highest average tag counts.
   Why: A pool that already covers the vocabulary is what makes a full-cover selector possible at a small budget.
   Note: In the paper this gave 306,044 samples, vocabulary 6,398, average 4.48 tags/query — i.e. the pool's own complexity is the number the selection has to beat.
5. **Run complexity-first diverse sampling (Algorithm 1)**
   Action: Sort `D` by `|T_q|` descending. Then repeatedly: reset the covered-tag set `T_s` to empty and walk `D` in sorted order, adding `q` to `D_s` and removing it from `D` whenever `|T_s ∪ T_q| > |T_s|`, until `|D_s| = N`.
   Why: The inner pass is a greedy set cover ordered by complexity, so the most multi-intent query that introduces any new tag always wins.
   Note: The outer loop re-runs the cover from an empty `T_s` once the vocabulary is exhausted, so the subset is a *stack* of complete covers. Count how many passes it takes; a small count means the diversity term is doing nothing and only the complexity sort is active.
6. **Fine-tune and evaluate**
   Action: Train on the selected subset and judge with GPT-4, averaging over three judgment rounds and reporting the standard deviation.
   Why: The judge is noisy enough that a single round is not a measurement — the authors say so.
   Note: Compare against a random subset of the same size that you ran yourself, not against leaderboard numbers produced under a different protocol.

## Parameters to set
- **N (budget)** — Role: subset size. How to set: it is your budget; the paper did not sweep it. Default/range: 6,000 out of 306,044, i.e. 1.96%. Effect: interacts with `|V|` through the outer-pass count, not with quality directly.
- **α (frequency filter)** — Role: drops rare raw tags. How to set: the authors call it "a hyperparameter related to the scale of the dataset", so scale it with the pool. Default/range: 20. Effect: sets the long-tail cutoff and therefore the vocabulary size that coverage is measured against.
- **DBSCAN similarity threshold `t`** — Role: tag granularity in semantic aggregation. How to set: as loose as you can without merging distinct intentions. Default/range: 0.05. Effect: this single number takes the vocabulary from 7,157 to 6,587.
- **FP-Growth support / confidence** — Role: which co-occurring tag groups get merged into one atomic tag. How to set: conservatively — only near-deterministic co-occurrences. Default/range: 40 / 99%. Effect: looser settings collapse genuinely distinct tags and inflate apparent coverage.
- **target complexity / target coverage** — Role: knobs for the decoupled analysis, not for production selection. How to set: fix one, sweep the other. Default/range: complexity swept over ten subsets from **6.7 to 16.6** average tags at fixed size and 100% coverage; diversity swept at fixed size and fixed complexity 5.0. Effect: this is the design that separates the two halves, and it is what showed one of them is inert.

## Validation checks
- Report achieved complexity (mean tags/row) and coverage of the selection **next to a random draw of the same size**. The paper's random baseline was 4.5 tags and 71.9% coverage. If your random draw already covers most of the vocabulary, the diversity term is doing nothing.
- Report per-source shares of the selection against the pool's, to see which sources the complexity sort concentrated on.
- Report total training tokens against a random draw's. Complexity-first inflates this; a row budget is not a token budget.
- Count how many outer passes of Algorithm 1 it takes to reach `N`, and check it against `ceil(N/|V|)` before trusting the output.
- Audit the tags themselves on a sample. The authors ran a 40-case, 3-annotator audit for exactly this purpose.

## Failure modes
- **The headline margin sits inside the judge's own noise**: the gap to the strongest baseline is smaller than the reported standard deviation across three judgment rounds.
- **Complexity-first is a length proxy.** More tags correlates with longer, multi-intent queries, so the sort is partly a length sort.
- **Math and code are complexity-high and diversity-low** (Fig. 2a). The two terms do not cancel; complexity-first pulls toward them.
- **Roleplay and reasoning were the two weakest categories** of the resulting model.
- **Tag recall is incomplete**, and the authors name this as the reason the fine-grained complexity trend is weak. Complexity is a noisy integer.
- **The vocabulary is corpus-specific.** Coverage is only meaningful relative to a fixed, refit vocabulary — you cannot compare coverage numbers across vocabularies.
- **Diversity is the half with no headroom.** The paper's own decoupled sweep found a plateau from 50% to 90% coverage, and random already sat inside it.

## Adaptation notes for instruction data selection
- **Split the method in two.** The tagger is the expensive, closed half. The two metrics and the greedy complexity-first cover run on *any* multi-label assignment and cost almost nothing. If anything from this card gets used, it should be Algorithm 1, not the tags.
- **A provenance field is not a tag vocabulary, and it is worth recording why.** One label per row makes complexity identically 1, so the sort is undefined; and any draw touching every source hits 100% coverage, so the diversity term is trivially saturated. Provenance is still useful as a *balance constraint* layered on top of another selector.
- **The realistic offline substitutes are all untested, and none of the paper's MT-Bench numbers may be attached to them.** TF-IDF terms from the instruction (top-`k` above a document-frequency floor) are the closest structural analogue to open-set tagging and keep both metrics defined. Verb–noun intention pairs extracted from the instruction are cheaper and more interpretable but give only one or two tags per row, so complexity loses its dynamic range. Embedding clusters are cacheable and reusable but hard assignment gives exactly one label per row, destroying the complexity half unless you assign each row to its top-`k` or radius-nearest centroids. Structural proxies — sentence count, list items, question marks, explicit constraint words — approximate "multiple intentions" without a tagger and are less length-confounded than raw character count. Every one of these introduces new free parameters the paper gives no guidance on.
- **A wide length spread is a trap for the complexity sort.** Any complexity proxy correlated with length sorts the long-form sources to the top and the terse ones to the bottom, so complexity-first ends up selecting largely one source — and Figure 2a says the sources it picks are the math-and-code end. Cap example length before any sort.
- **Diversity will usually be inert on a large heterogeneous pool.** With a modest vocabulary a random draw covers nearly everything, which is precisely what the paper measured. Budget attention to the complexity half.
- **Per-query versus per-session tagging rarely matters**, because multi-turn rows are typically a minority of a mixed pool; tag per query as the paper does.
- **Tag coverage protects the off-target slice.** Safety and multilingual data is where the most distinctive tags live, so a coverage objective will preserve it — the opposite of what a benchmark-facing selection wants.

## Implementation notes
- **Tagging is one generative call per row, not a forward pass.** At roughly 150 output tokens per row (tags plus explanations), cost scales as `rows x 150` generated tokens against your generation throughput. That dominates everything else and it applies whether the tagger is an API or a local checkpoint — a downloaded tagger removes the network dependency, not the compute.
- **Normalization is minutes of CPU**, but it depends on PhraseBERT weights and NLTK data, both of which are downloads.
- **Algorithm 1 is a sort plus a streaming set-union** over a sparse boolean `rows x |V|` matrix — seconds to minutes at any pool size the tagging step could reach. This is the reusable part of the paper and it needs no model at all.
- **The distilled tagger's accuracy cost is measured.** InsTagger is a LLaMA-2-7B fine-tuned on **773,511** tagging samples (1,000 held out), batch 512, **1 epoch** (more overfits). Tag-level F1 is **31.8%** exact match and **73.4%** fuzzy match at PhraseBERT cosine ≥ 0.8 — so a locally tagged pool is a materially noisier vocabulary than the API-tagged one every downstream number was measured on.
- **Storage is a sparse boolean matrix** plus the explanation strings, which are only needed for auditing and can be dropped afterwards.

## Evidence from the paper
- All downstream numbers are MT-Bench on 13B-class models, selecting **6,000** rows from a **306,044**-row pool. The selection reached **16.56** average tags per query against 4.48 in the pool, at 100% coverage.
- **The headline margin is inside the judge's noise.** The 6K model beat every open-source 13B baseline, but the gap to the strongest one is smaller than the ±0.04 standard deviation reported across three GPT-4 judgment rounds — the paper flags "noticeable randomness in GPT-4 judgments" as the reason it reports a deviation at all. The large margins are all against weak baselines, and the baseline scores were taken from the official leaderboard rather than rerun under the same three-round protocol. Against an RLHF chat model of the same base, the selected model is slightly behind.
- **Complexity is the half that worked.** Ten 6K subsets, all at 100% coverage, spanning average tag counts from 6.7 to 16.6, *all* beat a random subset at ~4.5 average tags. The trend is "positively correlated" at coarse grain but "less evident" at fine grain, which the authors attribute to incomplete tag recall.
- **Diversity had almost no headroom.** A random subset already covered **71.9%** of the vocabulary and performed similarly to a deliberately constructed 70%-coverage subset, and the curve shows "a plateau ranging from 50% to 90% coverage". This is the single most transferable negative result in the paper.
- **Per-category the model is uneven**: best on stem and extraction, comparable on humanities, second on math, coding and writing, and it "falls short on roleplay and reasoning".
- **The tagger itself is good, which is not the same as the selection being good.** GPT-4-judged tag precision 96.1 and consistency 86.6; a 1% human audit (40 cases, 3 annotators, majority vote) scored 100 on both; human–human Fleiss κ 0.47 against human–GPT Cohen κ 0.92 (precision) and 0.75 (consistency).

## Source paper
- **Title**: #InsTag: Instruction Tagging for Analyzing Supervised Fine-tuning of Large Language Models
- **Year**: 2023 (v1 2023-08-14, v2 2023-08-15)
- **Venue**: not stated on the arXiv abs page. **Paper ID**: arxiv-2308.07074v2
- **URL**: https://arxiv.org/abs/2308.07074 — **full text read** at https://arxiv.org/html/2308.07074v2
- **Code / tagger**: https://github.com/OFA-Sys/InsTag
