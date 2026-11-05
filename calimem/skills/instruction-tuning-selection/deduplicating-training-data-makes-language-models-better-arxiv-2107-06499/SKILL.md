# Deduplicating Training Data Makes Language Models Better

## One-line decision
Take the two algorithms and their thresholds — both are CPU-only, exact, and cheap — but do not take the results as a reason to expect a benchmark gain, because every effect measured here is a perplexity and memorisation effect at 100% of the surviving data, and the paper states outright that it does not study downstream benchmarks.

## Skill metadata
- **Skill type**: exact and near-duplicate detection over raw text, used first as a measurement and only then as a removal
- **Paper kind**: empirical-study — it measures duplication rates and their consequences; the two tools are engineering, not a selection criterion
- **Actionability**: high for the measurement, which transfers exactly and is cheap; low for the claimed benefits, which were measured on a corpus type and a training regime that a selection task does not share
- **Evidence quality**: full_paper

## Goal
Give a primary source for what exact and near-duplicate removal is, with the authors' own thresholds, so a duplicate rate measured on any pool can be compared against measured rates on four real corpora instead of against intuition.

## Problem signature
- Modality: raw text documents. No instruction/response structure is used or needed — a document is a token sequence.
- Data state: unlabelled corpus. No judge, no scorer, no model of any kind is used to find duplicates; the method needs no forward pass at all.
- Scale regime: **the evidence is web-scale pretraining corpora** — C4 364.87M examples / 177.3B tokens, RealNews 31.16M / 24.7B, LM1B 30.30M / 1.0B, Wiki-40B 2.93M / 2.25B. The models trained on them are T5 "XL" (1.5B, one per corpus) and T5 "base" (110M, three seeds x three corpora), **pretrained from scratch** — 152K steps at batch 4,800 for ~2 epochs of 365M examples, 131 hours on a 128-core TPU v3 pod slice.
- Evaluation: validation perplexity, memorised-token rate in generations, and train/validation overlap. **No downstream benchmark task is evaluated anywhere** — the paper states it addresses "how duplicate text in the LM training and validation sets impacts model perplexity and the extent to which generated text included memorized content".
- Selection budget: **none**. It removes duplicates and trains on everything that is left — 100%, 96.1% and 93.3% of C4 for the three trained models.

## Use when
- You are about to pay for any diversity or coverage lever and want the cheap pre-check first: measure the duplicate rate, and if it is Wiki-40B-like (0.39% of examples) rather than RealNews-like (13.63%), several levers have nothing to remove.
- You need defensible thresholds instead of invented ones. This paper supplies the tuned values and the evidence behind them.
- You want the *diagnostic* rather than the removal. The cluster-size distribution is the useful artifact: a pool whose clusters are all pairs and a pool with one enormous cluster want different treatment.
- You want the machinery for evaluation-set decontamination. ExactSubstr with the pool on one side and the eval sets on the other is the same suffix-array scan.

## Do not use when
- You want a benchmark improvement from removal alone. Not one downstream task appears in this paper.
- Your selection ratio is thin. Every result here is at 100% of the surviving data, nothing here measures a selected subset, and a thin unbiased draw from a large pool has little left to deduplicate.
- You want the released tool without a build environment. It is Rust, and its reported run used a 96-core / 768 GB VM.
- Your rows are short. On LM1B, ExactSubstr removed **8x less** data than NearDup because 90% of LM1B documents are under 50 tokens and so cannot contain a 50-token match at all.

## Required inputs
- **pool**: rows as token or byte sequences. For NearDup, whitespace tokens are enough — "documents are first space tokenized".
- **a tokenizer**, only for ExactSubstr, and only to fix what "50 tokens" means. The paper used a 50K BPE vocabulary; any consistent tokenizer works, but the threshold is not comparable across tokenizers.
- **nothing else.** No model, no embeddings, no labels, no held-out set.

## Optional inputs
- **evaluation or test sets**, put on the other side of the same scan, which turns the measurement into a decontamination index.
- **source labels**, to report per-source rates; duplicate density is not uniform across sources.
- **the alternative threshold pair** — Jaccard ≥ 0.9 with edit similarity ≥ 0.9, at `b = 20, r = 40, k = 800` — if you want higher precision than the headline configuration.

## Outputs
- **a duplicate-cluster id per row** from NearDup's connected components, plus the cluster-size histogram, which is the diagnostic deliverable.
- **a per-row fraction of tokens inside a duplicated 50-token substring** from ExactSubstr.
- **both rates in both units** — percent of examples and percent of tokens — because the two differ substantially on the same corpus.

## Assumptions and prerequisites
- A "document" is defined before anything is measured. For conversational rows the choice of unit changes the rate, so it must be recorded.
- The substring threshold is tokenizer-relative; "50 tokens" under one BPE vocabulary is not 50 under another.
- MinHash banding is a candidate generator only. The exact-Jaccard and edit-similarity checks are what make a pair a duplicate.
- The output is not keyed to any model, so it stays valid across later runs and model changes.

## Procedure
1. **Fix the unit**
   Action: decide what a "document" is for your rows — the full serialisation, all user turns, or the final assistant message.
   Why: the paper's documents are whole web pages; conversational rows are not, and the three choices give three different duplicate rates.
   Note: record the choice; a rate quoted without its unit is not comparable to anything.
2. **NearDup — signature and MinHash candidates**
   Action: space-tokenize, hash every consecutive **5-gram** and take the set of those hashes as the document signature; hash each signature element with `k` independent functions, keep the per-function minimum, and partition into `r` buckets of `b` hashes. Two documents agreeing in at least one bucket are a candidate pair, with `Pr = 1 - (1 - s^b)^r` for Jaccard `s`.
   Why: shingle sets are what Jaccard similarity is computed over, and banding turns an all-pairs comparison into a linear-time candidate generator.
   Note: the paper uses tabulation hashing (any 64-bit hash works) and did not ablate the n-gram size; `k = 9,000` with `r = 450, b = 20` is the published setting, sized for very high recall at web scale.
3. **NearDup — verify and cluster**
   Action: for each candidate pair compute the true Jaccard; if it exceeds **0.8**, compute `EditSim(x_i, x_j) = 1 - EditDistance / max(|x_i|, |x_j|)`; pairs above **0.8** are duplicates. Build a graph with an edge per duplicate pair, take connected components, and keep one member per component.
   Why: both filters, in that order — MinHash alone is the candidate generator, not the decision — and duplicates come in groups, not pairs, so the group is the unit of decision.
   Note: skipping either check turns a recall knob into a false-positive rate. Report the component-size histogram before deleting anything; that histogram is the deliverable of the pre-check use.
4. **ExactSubstr — find the repeated substrings**
   Action: build a suffix array over the concatenated corpus and linearly scan the sorted structure for a shared prefix of at least the threshold length. Where the released tool is unavailable, the equivalent is a rolling hash plus a sort: tokenize, concatenate to one sequence with document boundaries recorded, take a 64-bit rolling hash of every length-**50** window at stride 1, sort the hashes with their positions, scan adjacent equal hashes, and verify each hit against the actual 50-token spans to reject collisions.
   Why: this is the same scan as the published algorithm, restricted to a fixed length instead of any length.
   Note: bucket by the top hash bits and process in passes if the key array does not fit in memory.
5. **Report both, remove neither yet**
   Action: percent of examples with a duplicate (NearDup) and percent of tokens inside a 50-token repeat (ExactSubstr), globally and per source.
   Why: the two units are not interchangeable and the per-source split is what tells you whether to act.
   Note: on a train/test collision the eval item always survives — "we prioritized keeping a copy in the test or validation set and removing it from the train set".
6. **Only then decide the removal**
   Action: drop-all-but-one or cap-at-n, with a stated survivor rule, applied pool-side or selection-side, then refill to the budget.
   Why: the removal is a policy decision the measurement informs; it is not implied by the measurement.
   Note: any global removal also changes the source histogram and the token budget — report both before and after.

## Parameters to set
- **substring length threshold** — Role: how long a verbatim match must be to count. How to set: from the `m(k)` curve on your own data, `Pr[exists a second identical length-k substring]`. Default/range: **50 BPE tokens**; matches under 10 tokens are common and "account for 90% of tokens", the knee is at 10, manual inspection at 25 found no false positives, and the authors doubled 25 to 50 "to have an exceptionally large margin for error". Effect: lowering it toward 10 makes the method meaningless; raising it excludes short rows entirely.
- **n-gram size (NearDup)** — Role: granularity of the shingle set. How to set: keep the published value unless you have a reason. Default/range: **5**, space-tokenized. Effect: not ablated in the paper.
- **number of hashes `k`** — Role: MinHash signature length, i.e. Jaccard estimation precision. How to set: from the banding curve at your target Jaccard. Default/range: **9,000**. Effect: a recall knob, not a quality knob — "with different parameters, the algorithm could be made much more energy efficient while producing similar results".
- **(b, r)** — Role: banding, which sets the candidate-generation curve. How to set: solve `Pr = 1 - (1 - s^b)^r` for the recall you want at your Jaccard threshold. Default/range: **b = 20, r = 450** for the 0.8 target; **b = 20, r = 40, k = 800** for the 0.9 alternative. Effect: it moves recall only; precision is set by the verification steps.
- **Jaccard and edit-similarity thresholds** — Role: what counts as a near-duplicate. How to set: use the pair together, not one alone. Default/range: **0.8/0.8** headline, **0.9/0.9** alternative. Effect: both thresholds' left tails vanish at the same point, which is the authors' argument that 0.8 captures "the majority of actual near duplicates".
- **split priority** — Role: which side of a train/test collision keeps the row. How to set: the eval item always survives. Default/range: as published. Effect: reversing it manufactures contamination instead of removing it.

## Validation checks
- Report the duplicate rate in **both** units and do not mix them. C4 reads 3.04% as a fraction of examples and 7.18% as a fraction of tokens; quoting one number as "the duplicate rate" is how this gets misreported.
- Compare your measured rate against the paper's four explicitly, and report the cluster-size histogram rather than a rate alone. Coming in near 0.39% is itself the finding; a pool of pairs and a pool with one giant cluster need different decisions.
- Cross-check the two methods against each other: what fraction of NearDup's removals contain a verbatim 50-token match? The paper got 77% on C4. A very low number means the threshold is too long for your row lengths, not that the methods disagree.
- Check per source how many rows are even eligible for ExactSubstr. Any row under 50 tokens cannot match, and LM1B's 8x collapse is exactly this failure.
- Report the source histogram and total training tokens before and after removal. Any global dedup is silently also a composition and token-budget change.

## Failure modes
- **Reading a pretraining result as a fine-tuning result.** Everything measured here is perplexity and memorisation for a model trained from scratch on ~100% of a web corpus. Carrying "up to 10% lower perplexity" into a claim about benchmark scores is a fabrication by transplant.
- **The 50-token threshold is calibrated to web pages.** It was chosen by doubling 25 for margin on corpora whose mean document is 486-793 tokens, and 90% of one corpus's short documents were ineligible. Verify eligibility per source before trusting a low rate, and remember the threshold is not transferable across tokenizers — the gap is largest exactly where a pool is unusual, in non-Latin script, LaTeX or code.
- **MinHash without the verification steps.** Banding is a soft probability curve; the paper only calls a pair duplicate after an exact Jaccard check and an edit-similarity check.
- **ExactSubstr deletes substrings, not rows.** That is fine when editing a pretraining corpus. Where the action space is "select rows, do not edit them", use ExactSubstr only as a measurement or as a decontamination index, never as an edit — and note that pool-internal duplication and train/validation overlap are different keys and different moves, though the paper measures both.
- **Deduplicating away things you wanted.** The authors name attribution text and tasks that "explicitly require memorization, like document retrieval or closed-book question answering" as plausible casualties — and templated instruction prefixes are near-duplicates by construction *and* the format the source exists to teach.

## Adaptation notes for instruction data selection
- **The duplicate rate is the deliverable, not the removal.** Every number in this paper was produced by running the two algorithms and reporting what they found; the training experiments came after. Run the measurement first and compare against 0.39% / 3.04% / 4.86% / 13.63% before proposing any removal.
- **Expect the curated end of the range, and check generated sources hardest.** Wiki-40B, the one hand-curated corpus, came in at 0.39%, and the authors attribute even that to "automatically generated pages ... This shows the strength of manual curation". Template- or persona-generated instruction sources are precisely the mechanism that produced C4's 250,933-member cluster — text differing only in slot fillers. That is a hypothesis with a cheap test, not a known fact.
- **Run NearDup per source as well as globally.** A global rate averages a template-generated source against a human-written one, and the 35x spread across four corpora is the argument for not reporting a single number.
- **Set the threshold against your row lengths before running, not after.** Reproduce the `m(k)` curve on a sample — it is a few minutes of the same rolling-hash code — and put your own knee next to the paper's 10. Multi-turn sources also need an explicit unit: a duplicate of the first user turn and a duplicate of the whole conversation are different claims.
- **The most reusable output is the decontamination index, not the row deletions.** The same ExactSubstr scan with evaluation items on the other side builds an overlap index against benchmarks the pool was never decontaminated against, from the same pass.
- **If one source comes back high, the move is a per-source cap, not a global purge.** A global purge changes the source histogram and the token budget at the same time, and with a wide per-source length spread, removing duplicates from a long source moves several times more training tokens than removing the same row count from a short one.
- **Do not expect a benchmark move, and do not run removal alone.** The paper supplies no counter-evidence either way because it never selects a subset. Its honest contribution is a floor: a diversity method that does not beat "random after basic deduplication" has not earned a run.

## Implementation notes
- **Both methods are CPU-only and linear in corpus size.** NearDup is `O(N)`; ExactSubstr's suffix array costs 8 bytes per token, so memory scales as 8 x total tokens and the rolling-hash substitute has the same footprint for keys plus the same again for positions.
- **Measured anchors to scale from**: a 4 GB / 3M-example suffix array built in **2.3 minutes wall-clock / 2.1 CPU-hours**; the 350 GB C4 array took **under 12 hours wall-clock ≈ 1,000 CPU-hours**, after which deduplicating C4 itself ran in **under an hour**. Timings are on a 96-core / 768 GB cloud VM.
- **The MinHash signature length is a recall knob and scales down with N.** The published `k = 9,000` is sized for web scale and consumed ~41.5 kWh on English C4. From the paper's own `Pr = 1 - (1 - s^b)^r`, `b = 11, r = 40` (`k = 440`) gives P = 0.973 at Jaccard 0.8 and 0.135 at 0.6 — 20x fewer hashes with the verification steps unchanged, so precision is unaffected.
- **The output is small, computed once, and model-independent**: a cluster id and a scalar per row, valid for every later run, and reusable unchanged as a decontamination index by putting the eval sets on the other side of the same scan. Unlike an embedding cache, no future model change invalidates it.

## Evidence from the paper
- **Duplicate rate is driven by corpus character, not size.** NearDup finds a duplicate for 0.39% of Wiki-40B train examples, 3.04% of C4, 4.86% of LM1B and 13.63% of RealNews — a 35x spread, with the smallest corpus the cleanest and a ten-times-larger one dirtier.
- **The two units disagree and both must be reported**: C4 is 3.04% of *examples* under NearDup and 7.18% of *tokens* under ExactSubstr. ExactSubstr removes no examples outright — it excises substrings.
- **Duplicate mass is heavy-tailed.** In C4, 1.8M near-duplicate clusters are a single pair, 280 clusters hold over 5,000 examples, and the largest holds **250,933**; one 61-word sequence appears 61,036 times in train and 61 times in validation.
- **The two methods largely agree**: 77% of the training examples NearDup removes from C4 contain at least one verbatim length-50 match found by ExactSubstr.
- **Memorisation falls about 10x.** Prompted with 32 tokens from duplicated training examples, the model trained on the original corpus emitted 35.88% memorised tokens against 3.34% and 5.71% for the two deduplicated models, and reproduced the ground-truth continuation "over 40% of the time". On unique prompts all three models are nearly identical — the control that makes the claim credible.
- **Perplexity is not hurt and is sometimes helped, but is mostly unquantified.** The prose states deduplication "does not hurt perplexity" and "in some cases ... reduces perplexity by up to 10%", with one model improving "by almost 3 points perplexity" against a seed-to-seed spread of about 1 point. The direction that matters is stated without numbers: deduplicated models have *higher* perplexity on the duplicated validation slice and unchanged perplexity on the unique slice — the original model's advantage was on the duplicated slice only.
- **Train/test overlap inflates reported numbers in released models.** On one official validation set a released model scores 21.77 perplexity overall but 10.11 on the items with a near-duplicate in train and 23.58 on the unique ones; in released generations, 1.38% of one model's output tokens and more than 5% of another's are verbatim ≥50-token matches of their training corpora. This leakage mechanism is scale-free, and it is the part of the paper that argues for a decontamination index rather than for deduplication.

## Source paper
- **Title**: Deduplicating Training Data Makes Language Models Better
- **Year**: 2022 (v2, 24 Mar 2022; v1 14 Jul 2021)
- **Venue**: ACL 2022
- **Paper ID**: arxiv-2107.06499v2
- **URL**: https://arxiv.org/abs/2107.06499
- **Full text read**: https://arxiv.org/html/2107.06499 (LaTeXML full text, incl. Appendices A-E)
- **Code released by authors**: https://github.com/google-research/deduplicate-text-datasets — Rust, extends `BurntSushi/suffix` with >4 GB support, raw-byte sequences, and off-disk streaming of the array.
- **Not recoverable from the HTML**: Figures 1, 2, 3, 5, 6, 7, 8 render as images with no numeric table and no alt text. The per-corpus perplexity bars, the memorisation distribution, the `m(k)` threshold curve, the near-duplicate similarity histograms and the cluster-size distributions are quoted only where the prose states a value.
