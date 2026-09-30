# Every Sample Matters: Leveraging Mixture-of-Experts and High-Quality Data for Efficient and Accurate Code LLM

## One-line decision
Use this skill when you are filtering raw code and code-adjacent text at pretraining scale and want quality signals that read the program rather than the prose — AST parses, comment ratios, repository metadata, import graphs; avoid it when your pool is already curated instruction pairs, where these operators have nothing left to cut.

## Skill metadata
- **Skill type**: program-analytic and classifier-based filtering of raw code and code-related text, gated by a small-model ablation
- **Paper kind**: operational-method (this card covers the data half of a model report; the mixture-of-experts architecture is out of scope)
- **Actionability**: high for the rule filters and the ablation gate; medium for the classifier stages, which need a teacher LLM and a labelled seed set
- **Evidence quality**: full_paper

## Goal
Define code data quality as something measurable by program analysis and cheap classifiers rather than by an LLM judge per row, and route every candidate dataset through a fixed pipeline that ends in a training-run gate.

## Problem signature
- Modality: raw source files, whole repositories, code-related web pages, code-comment pairs, notebooks, Markdown, pull requests, and synthesised instruction data.
- Data state: unfiltered crawl output — GitHub as of June 2024, Common Crawl as of August 2024, plus The Stack, The Stack v2, Dolma, and Matrix.
- Scale regime: token-scale, not row-scale. 1,100B tokens of source code across 618 languages, 119B tokens of code-related text, 18.8M SFT instructions, 1.4M preference pairs.
- Model requirement: a teacher LLM for labelling, a small model (they used 1B) for the ablation gate, and a reward model for the preference stage.

## Use when
- You are assembling a pretraining or annealing corpus and need a defensible reason to keep or drop each source.
- Your candidate data is code-adjacent text — notebooks, issues, PRs, docs — where source-code filtering rules do not transfer.
- You want quality signals that survive at billions of tokens, where per-row LLM judging is not affordable.

## Do not use when
- You are ranking within an already-clean instruction set; the operators here mostly remove garbage, not mediocrity.
- You cannot spend a small-model training run per candidate dataset. The ablation gate is the pipeline's actual decision rule and the rest is preparation.
- Your data has no repository structure or file provenance; the dependency-graph and metadata filters go dark.

## Required inputs
- **raw corpus with provenance**: file paths, repository identity, and star/fork counts, since repository metadata is one of the three filter families.
- **teacher LLM**: used to label high-quality code for the classifier, to score web pages, and to judge code-comment consistency.
- **small ablation model**: a 1B model plus a held-out slice of the existing corpus to run control-versus-experiment comparisons.

## Optional inputs
- **AST parsers**: Tree-sitter grammars, required only for the repository-level and syntax-correctness paths; the concatenation supports 16 languages.
- **reward model**: for the preference-data stage; the paper used Llama-3.1-Nemotron-70B-Reward.
- **benchmark decontamination lists** for the deduplication and decontamination step before fine-tuning.

## Outputs
- **accepted datasets** with a token count and a stage assignment (pretraining, annealing, or post-training).
- **per-file quality scores** from a FastText classifier, reusable to filter at the repository level by averaging.
- **a composite quality score** per dataset from rule verification plus LLM and human sample scoring.

## Assumptions and prerequisites
- Code quality is partly observable without execution: comment ratio, effective lines of code, and whether the file parses.
- Repository popularity is a usable prior; star count, fork count, and file count are treated as quality features.
- Filtering rules are not portable between source code and code-related text — the paper builds two disjoint rule sets and says so explicitly.
- Every claim about a dataset's value is settled by a training run, not by the scores that produced it.

## Procedure
1. **Split the rule sets before writing any rule**
   Action: Maintain one rule set for source code and a separate one for code-related text.
   Why: The source-code rules include line-length caps — 1,000 characters maximum, 100 characters average — that would delete legitimate prose, notebooks, and Markdown.
   Note: The text rule set adds its own removals, notably samples that are mostly image references, links, or placeholders.
2. **Apply the source-code rules**
   Action: Start from the StarCoder criteria as used by DeepSeek-Coder, then add: drop a sample if URLs or IPv4/IPv6 addresses exceed 60% of the content; if email addresses, phone numbers, or date-time strings exceed 50%; if it contains garbled characters; or if inter-line repetition or word duplication exceeds 70%.
   Why: These thresholds came from quality-assessment feedback on the earlier passes, not from the literature.
   Note: Generated files, log dumps, and address tables are what the percentage rules are aimed at. Follow them immediately with near-duplicate removal and toxic-content stripping, so the later scoring passes are not spent on copies; benchmark decontamination is a separate pass run again before fine-tuning.
3. **Score code quality with three filter families**
   Action: Compute code metrics (comment ratio, effective lines of code, syntax correctness via AST analysis); score with a FastText classifier trained on code that a teacher LLM labelled high-quality; and filter on repository metadata (stars, forks, file count).
   Why: The three families are near-independent — the metrics read the file, the classifier reads learned style, the metadata reads the community's judgement.
   Note: This yielded about 95B tokens characterised by high comment ratios and high quality scores, reserved for annealing. A second, independent pass using BERT classifiers, perplexity-distribution analysis, and askLLM produced a further ~87B.
4. **Build repository-level samples through the import graph**
   Action: Parse imports at the AST level with Tree-sitter rather than by regex, resolve each import to a file in the repository by path search and package naming convention, build a directed graph, then apply a lexicographical topological sort so dependencies precede dependents.
   Why: File-level training discards inter-file structure; the sort makes a repository into one ordered sample.
   Note: The sort is extended to handle cycles — when the minimum in-degree exceeds zero a node is removed to break the cycle. Implicit and dynamic imports cannot be resolved, so some repositories simply fail to concatenate. Filter the successes on average per-file quality score, average comment ratio, and average effective code lines.
5. **Recall code-related web pages in three stages**
   Action: Train a FastText classifier on 500K StackOverflow positives against 500K random Common Crawl negatives, with BPE tokenisation, and recall from 280B pages. Then score sampled pages with an LLM on code relevance, educational value, and cleanliness on a 1-5 scale, forming about 1M positives (score at least 3) and 1M negatives (below 3), and retrain. Finally fine-tune a DistilRoBERTa-base scorer on the LLM scores and keep only pages it scores 5 out of 5.
   Why: The first two rounds were judged insufficient on inspection; the escalation to a transformer scorer with a maximum-score cut is what produced usable data.
   Note: HTML-to-text parsing quality materially affected the outcome, and the team had to improve parsing for mathematical and code content specifically. The same DistilRoBERTa scorer is later reused to pre-screen Markdown files.
6. **Sanitise code-comment pairs syntactically, then semantically**
   Action: Deduplicate by MD5; require code of 30 to 100,000 characters and 1 to 100 lines; require a non-empty comment of 30 to 100,000 characters with under 80% special characters; drop comments carrying TODO, BUG, or FIXME markers. Then have a teacher LLM judge comment-code consistency through a fixed four-step chain, distil that into a fine-tuned Qwen2-0.5B, and drop everything the small model labels inconsistent.
   Why: The rules remove syntactic junk; only the semantic pass catches a well-formed comment that describes different code.
   Note: The teacher chain is explicit — break the code down line by line, compress to one sentence, compare the comment against that sentence with a written rationale, then emit a boolean. The distilled 0.5B model was trained on 19.2K of 25.6K labelled pairs and reported 0.91 F1, which is what makes labelling 1.46B candidates affordable.
7. **Gate every candidate dataset on a small-model ablation**
   Action: Train a 1B model twice from the same checkpoint for the same token count — the control continues on the original corpus, the experiment mixes the candidate with a sample of the original at 1:1 — and admit the candidate only if it wins across code benchmarks.
   Why: This is the pipeline's decision rule; scores and thresholds only decide what reaches this test.
   Note: Data whose composite quality score falls below the threshold — the paper's example is 85 out of 100 — never reaches the gate and is sent back for reprocessing instead.
8. **Filter preference pairs by reward-model ceiling**
   Action: Generate several answers per question from a mix of models, rank them with a reward model, and discard the question entirely when even its best answer scores below a threshold.
   Why: A preference pair between two bad answers teaches the wrong contrast.
   Note: The authors report ablations showing this filter, not the pair construction, is what improved the preference data.

## Parameters to set
- **content-composition thresholds** — Role: proportion of a source file allowed to be URLs, addresses, contact strings, or repeated lines. How to set: derived from inspecting what the previous pass let through. Default/range: 60% for URLs and IP addresses, 50% for emails, phones, and date-times, 70% for inter-line repetition and word duplication. Effect: these are the cheapest filters in the pipeline and remove generated and log-like files before anything expensive runs.
- **line-length caps** — Role: source-code-only shape constraint. How to set: apply to code, never to code-related text. Default/range: 1,000 characters maximum, 100 characters average per line. Effect: applied to text data this deletes prose and notebooks wholesale, which is the paper's stated reason for two rule sets.
- **web-page score cut** — Role: acceptance threshold on the DistilRoBERTa scorer. How to set: take only the top of the scale. Default/range: 5 out of 5. Effect: the two looser rounds before it were both judged inadequate on inspection, so a lower cut reproduces the failure they were escalating away from.
- **composite quality threshold** — Role: gate before the ablation stage. How to set: as a percentage over combined rule, LLM, and human sample scoring. Default/range: the paper's example is 85 out of 100. Effect: below it, data is reprocessed rather than dropped, so this controls rework volume more than corpus size.

## Validation checks
- Run the control-versus-experiment ablation for every dataset, not once for the pipeline. It is the only step in the paper that produces a keep-or-drop verdict from evidence rather than from a score.
- Inspect your HTML-to-text output before blaming a recall classifier. Poor parsing of code and mathematical content degraded results here independently of the classifier.
- Check that source-code rules are not silently running over your text data. A line-length cap is the failure that will not announce itself.
- Confirm the repository concatenation actually succeeded for the repositories you care about; unresolvable dynamic imports drop repositories out of the corpus quietly.

## Failure modes
- Syntax correctness and comment ratio say nothing about whether the code works. The authors close by naming execution-correctness checking at function, file, and repository level as the missing piece.
- Regex-based import detection misattributes dependencies; the AST route exists because of this, and even it cannot see implicit or dynamic imports.
- A FastText or DistilRoBERTa quality scorer inherits whatever the teacher LLM considered good code, and that bias then propagates into every downstream stage that reuses the score.
- Filtering hard on comment ratio biases toward documented, tutorial-shaped code and against terse idiomatic code that is perfectly good.

## Adaptation notes for code data selection
- The distinctive contribution here is program-analytic quality: parse the file, count effective lines, measure the comment ratio. These are computable on any code pool without a model and are the cheapest quality columns you can add.
- Repository-level filters are just averages of file-level scores, so build the per-file score first and the repository filter comes free.
- Two-phase sanitisation — cheap rules first, distilled semantic model second — is the general shape worth copying: it puts a 0.5B model, not a teacher, on the billion-row path.
- Data selection here is inseparable from stage assignment. The highest-scoring 95B slice was reserved for annealing rather than mixed into general pretraining, so quality decided placement, not just admission.
- Post-training composition was roughly 3:1:1 across code, general natural language, and mathematics, with general-language data retained deliberately to protect instruction following.

## Implementation notes
- Costs concentrate in the teacher-LLM labelling passes and in one 1B training run per candidate dataset; the rule filters and FastText scoring are cheap enough to run over the whole crawl.
- The distilled consistency model is what makes the code-comment path tractable: 25.6K teacher labels amortised over 1.46B candidate pairs.
- Models and a substantial share of the annealing and post-training data are released at https://huggingface.co/inclusionAI/Ling-Coder-lite

## Evidence from the paper
- The pipeline's authority rests on the ablation gate, not on the scores: a candidate dataset enters the corpus only after a 1B model trained on a 1:1 mixture of it beats a control trained on the original data alone for the same token budget.
- Two rounds of classifier-based web recall were judged insufficient by inspection before the DistilRoBERTa top-score cut produced usable data, so the paper is direct evidence that a single FastText recall pass is not enough for code-related web text.
- Composition findings run the other way from a naive "more code is better": an excessive raw-code share compromised natural-language ability, so the raw-code proportion was reduced stage by stage while code-related and synthetic shares grew.
- Distillation transferred the teacher's comment-consistency judgement to a fine-tuned Qwen2-0.5B at roughly 0.90 precision, 0.92 recall, and 0.91 F1 on held-out labels, which is what made judging 1.46B candidate pairs affordable.
- For preference data, ablation showed that discarding a question when even its best-ranked answer fell below a reward threshold was what improved quality — the filter mattered more than how the pairs were generated.
- The paper states plainly that its quality signals stop at syntax and style, and lists execution-correctness verification as future work.

## Source paper
- **Title**: Every Sample Matters: Leveraging Mixture-of-Experts and High-Quality Data for Efficient and Accurate Code LLM
- **Year**: 2025
- **Venue**: arXiv preprint (CodeFuse & Ling Team, Ant Group)
- **Paper ID**: arxiv-2503.17793
- **URL**: https://arxiv.org/abs/2503.17793
- **arXiv ID**: 2503.17793v1
