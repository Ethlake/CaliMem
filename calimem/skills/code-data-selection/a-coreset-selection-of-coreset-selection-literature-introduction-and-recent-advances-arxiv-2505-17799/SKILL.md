# A Coreset Selection of Coreset Selection Literature: Introduction and Recent Advances

## One-line decision
Use this skill to find out whether the selection idea you are about to build already has a name and a known failure mode; avoid it when you need an implementable recipe, because it gives one objective and one paragraph per method, not tuned procedures.

## Skill metadata
- **Skill type**: taxonomy of the coreset-selection field, organised by what signal a method consumes
- **Paper kind**: survey
- **Actionability**: medium — the taxonomy and the regime advice are directly usable; individual methods are sketches that send you to the primary paper
- **Evidence quality**: full_paper

## Goal
Unify three lines of coreset research — training-free, training-oriented, and label-free — into a single taxonomy, so that methods described under different problem statements (coverage, informativeness, optimisation) can be compared on the signal they actually use.

## Problem signature
- Modality: image classification is where the comparable evidence sits; the survey says so explicitly and explains why NLP and large-scale vision comparisons are confounded.
- Data state: a fully labelled pool for most families, inputs only for the label-free family, a partially labelled pool for the active-learning framing.
- Scale regime: the standard benchmarks (CIFAR-scale to ImageNet-1K), with a separate section on trillion-token LLM corpora.
- Model requirement: none for training-free methods, a partially trained model for training-oriented ones, a pretrained encoder for label-free ones.

## Use when
- You are about to invent a selection criterion and want to check it against the existing families first.
- You must choose a family before you have budget to benchmark several.
- You are reading selection papers that use different vocabulary for the same object and need a common frame.
- You want the field's stated boundary conditions: which families break under label noise, which break at extreme pruning ratios.

## Do not use when
- You need implementation detail for one method. Every entry here is compressed to an objective and a caveat.
- You want a benchmark you can trust as a ranking. Its comparisons are drawn from one protocol on standard image benchmarks.
- Your problem is data quality filtering rather than subset selection; the survey notes the two get entangled at web scale and are not the same operation.

## Required inputs
- **a selection idea, or a decision to make**: the taxonomy is a lookup structure, not a pipeline.
- **an honest statement of what signal you have**: inputs only, a pretrained embedding, partial training dynamics, labels, a held-out set.

## Optional inputs
- **a target pruning ratio**: several of the survey's recommendations are stated as functions of it.
- **a noise or outlier estimate for the pool**: the family recommendation changes when labels are corrupted.

## Outputs
- **a family name** for the move you are considering, and the primary citations under it.
- **the known trade-off** of that family: what it optimises, what it drops, and its relative cost.

## Assumptions and prerequisites
- The organising axis is what signal selection consumes, not what it optimises. Two methods with the same objective sit in different families if one needs training dynamics and the other does not.
- "Importance" is treated as proxy-dependent throughout, not as a single quantity that different methods estimate more or less well.
- Comparisons assume a shared protocol; the survey's own experiments train ResNet-18 for 200 epochs and score training-oriented selectors from a 10-epoch partial run, averaged over 5 seeds.

## Procedure
1. **State the signal you have**
   Action: Decide whether selection may read labels, may read a pretrained embedding, and may read training dynamics from a partial run on the pool itself.
   Why: This is the taxonomy's top-level split and it removes most of the field immediately.
   Note: The training-free / training-oriented / label-free split is about availability, not quality. Label-free does not mean unsupervised in the classical sense; it means the selection never touches ground-truth labels, even though the downstream training may.
2. **Place the move in the training-free branch**
   Action: If it uses only geometry or statistics of the inputs, it is random selection, Herding (greedily match the coreset's feature mean to the dataset's), or k-Center Greedy (minimise the maximum distance from any unselected point to its nearest selected one).
   Why: These are the classical geometric coresets and remain the baselines everything else must beat.
   Note: Herding and k-Center differ in objective, not just implementation — moment matching preserves the global mean and can miss multi-modal structure, while k-Center targets coverage and ignores the learned decision boundary. Both inherit whatever the embedding gets wrong; swapping in a foundation-model encoder turns them into plug-and-play selectors, which is what the modern label-free methods mostly are.
3. **Place it in the training-oriented branch**
   Action: If it reads training dynamics, sort it into one of five families: scoring-based (forgetting events, GraNd/EL2N gradient norms, sensitivity-based importance sampling); decision-boundary-based (DeepFool's adversarial perturbation distance, contrastive active learning); submodularity-based (facility location for coverage, graph cut for redundancy, and the information-measure methods FASS, PRISM, SIMILAR); gradient-matching (CRAIG, GradMatch); and bi-level (RETRIEVE, GLISTER).
   Why: These five names cover most of what practitioners reinvent.
   Note: The line the survey draws between the last two families is the one worth remembering. Gradient matching asks "does this subset reproduce the training gradient?" and needs no held-out data; bi-level asks "does training on this subset reduce a held-out loss?" and cannot work without one. Gradient matching therefore speeds up optimisation with only indirect generalisation gains, while bi-level targets generalisation directly at the price of depending on how the validation set was built.
4. **Place it in the label-free branch**
   Action: If no labels are available, the moves are pseudo-labelling by deep clustering and then applying a standard training-oriented score (ELFS), or embedding with a pretrained vision-language model and selecting for coverage (ZCore).
   Why: The label-free family is mostly the earlier families run on substitute signals.
   Note: Their failure mode is shared and specific — brittle representations. Pseudo-label noise and embedding misalignment propagate into every downstream score, so coverage-style selection in a transferable embedding is safer here than pseudo-label-driven hardness scoring.
5. **Check the coverage-versus-difficulty axis**
   Action: Ask whether your criterion keeps hard, boundary-defining examples or preserves the distribution's modes, and whether you need both.
   Why: This is the survey's central practical tension, and most families sit at one end of it.
   Note: Hard-sample scoring sharpens boundaries but collapses coverage and over-selects outliers; coverage-centric objectives preserve modes but miss boundary refinement. The survey's suggested response is an explicit budget split between the two that moves with dataset size and pruning ratio, which is itself an unclaimed research direction rather than a validated recipe.
6. **Check the pruning-ratio regime**
   Action: Locate your compression level, since the family recommendation flips with it.
   Why: The same criterion can beat and lose to random depending only on the ratio.
   Note: The survey's summary is coverage and submodular objectives at extreme compression to avoid mode dropping, and score-based methods at moderate compression for model-specific utility. It also warns that submodular maximisation becomes intractable when the coreset itself stays large.
7. **Check what happens under noise**
   Action: Assume your labels are imperfect and re-ask which family survives.
   Why: Most methods are developed and tuned under an implicit clean-data assumption that operational pools violate.
   Note: In the survey's own 10%-label-corruption experiment, geometry-based methods, gradient-matching methods and GraNd degraded most, while forgetting, contrastive active learning and graph cut held up better. The survey argues outlier and OOD filtering should be a required stage of a selection pipeline rather than optional pre-processing.

## Parameters to set
- **pruning ratio** — Role: the fraction of the pool discarded. How to set: from your compute budget, then re-check the family choice against it. Default/range: the survey discusses everything from mild pruning to above 90%. Effect: random selection stays competitive until the ratio gets aggressive, then degrades; the easy-versus-hard ordering also flips with it.
- **selection signal** — Role: which branch of the taxonomy is available. How to set: dictated by whether you can train on the pool and whether you have labels. Default/range: training-free, training-oriented, label-free. Effect: it fixes both the cost and the transferability of the resulting subset.
- **embedding** — Role: the feature map that every geometry-based and label-free method depends on. How to set: prefer a strong self-supervised or vision-language encoder over a task-trained backbone. Default/range: DINO/DINOv2 or CLIP-style encoders. Effect: the survey's claim is that embedding quality, not the selection objective, is what mostly determines these methods' behaviour.
- **scoring checkpoint** — Role: how far into training the scores are read for training-oriented methods. How to set: a short partial run. Default/range: 10 epochs of pretraining for scoring in the survey's own experiments. Effect: scores read too early are noise; read too late they cost as much as the training you are trying to avoid.
- **coverage/difficulty split** — Role: how the budget is divided between representative and hard examples. How to set: no validated default; the survey flags it as an open direction and points to work that keeps a small fraction of redundant samples alongside hardest-first selection. Default/range: unspecified. Effect: it is the main lever against mode collapse at aggressive ratios.

## Validation checks
- Confirm your criterion actually beats random at your ratio and your pool size, and report both. The survey is explicit that random is a strong baseline in over-parameterised settings.
- Report selection cost next to accuracy. The survey's cost ordering puts random, forgetting, GradMatch, Herding and CRAIG cheapest; k-Center Greedy and DeepFool much more expensive; and GraNd most expensive of all, at 1.5 days on a single GPU for ImageNet-1K.
- Re-run your comparison with corrupted labels before deploying, since family rankings reorder under noise.
- Vary the architecture and the fine-tuning protocol before claiming a subset generalises; the survey names cross-architecture transfer as an untested assumption in most published results.

## Failure modes
- Reinventing a named method and evaluating it only against random, missing the family's known weakness.
- Reading the cost figures or the corruption experiment as a ranking. They come from one protocol on standard image benchmarks.
- Assuming the image-classification evidence transfers. The survey itself argues NLP and large-scale pretraining comparisons are confounded by tokenisation, deduplication pipelines, domain mixing and budget sensitivity, and get entangled with quality filtering.
- Treating "coreset selection" and "active learning" as the same problem. The survey formalises both and notes methods cross over, but the available signal differs.
- Over-selecting outliers with hardest-first scoring in a pool whose noise rate you have not measured.

## Adaptation notes for code data selection
- The families port directly; the signals do not. Scoring-based selection needs per-row training dynamics from a partial fine-tune, which for instruction data means per-example loss or gradient norm aggregated over response tokens — a choice the image literature never had to make.
- Decision-boundary methods have the weakest analogue. There is no classification boundary in a generative instruction task; the nearest equivalent is disagreement between checkpoints or samples, which is a different and less studied quantity.
- Submodular coverage methods transfer best, because they need only an embedding and a similarity kernel. For code, the kernel choice — surface text, AST, or an embedding model — is where the domain knowledge enters, and it matters more than the submodular function.
- The label-free branch is the default state for a raw code pool: no gold labels, only a pretrained encoder. The survey's warning applies squarely here, that pseudo-label-driven hardness scoring is brittle and coverage in a good embedding is the safer bet.
- The survey's own LLM-pretraining section describes web-scale practice in these terms: perplexity-based scoring, quality filters, and MinHash-LSH deduplication as coverage. That deduplication step removed about half the tokens of one 1.2T-token corpus, which sets the scale of redundancy you should expect in a scraped code pool before any clever selection.
- The coverage-versus-difficulty tension has a specific code form: hard rows are long, unusual, or near-broken programs, and difficulty scoring will preferentially keep exactly the rows most likely to be wrong.

## Implementation notes
- This is a reading map, not a codebase. Its cost is one read; use it before committing engineering time to a family.
- The cost ordering and the noise-robustness table are the two pieces of original measurement worth extracting; both come from one benchmark protocol, and the survey reports them with seed variance.
- The taxonomy figure and the notation table are the fastest entry points if you already know the field and only want placement.
- Cross-references out of it are dense; treat each family entry as a pointer to the primary paper rather than as a description you can implement from.

## Evidence from the paper
- The contribution is organisational: prior surveys covered either classical geometric coresets or active learning, and this one puts training-free, training-oriented and label-free methods on one axis, adding submodular formulations, bi-level optimisation and pseudo-labelling that earlier reviews omitted.
- The clearest distinction it draws is between gradient matching and bi-level selection: the first reconstructs the training update direction and needs no held-out data, the second optimises a held-out objective and cannot exist without one. Any generalisation gain from the first is incidental.
- On scaling, it reports the standing argument that pruning can break power-law scaling — a well-chosen subset can achieve a better error-versus-size exponent than random subsampling — and the accompanying result that easy, high-margin examples are preferable for small pools while hard, low-margin ones are preferable for large pools. Its own CIFAR-10 experiments put the crossover near a 10% subset size, and it notes work that partially disagrees by keeping some redundant samples alongside hardest-first selection.
- It measures robustness by corrupting 10% of labels under a fixed protocol and finds the family ranking reorders: geometry-based, gradient-matching and gradient-norm methods degrade most, forgetting and graph cut hold up, and one boundary-based selector at a 10% pruning ratio beat training on the full corrupted pool.
- It quantifies the cost spread across families, from near-zero for random through to over a day on a single GPU for gradient-norm scoring at ImageNet-1K scale, which is the figure that decides most real family choices.
- Its stated open problems are outlier and OOD filtering as a required pipeline stage, benchmarks that vary architecture and domain shift rather than reporting mean accuracy alone, and adapting selection to foundation models.

## Source paper
- **Title**: A Coreset Selection of Coreset Selection Literature: Introduction and Recent Advances
- **Year**: 2025
- **Venue**: arXiv preprint
- **Paper ID**: arxiv-2505.17799
- **URL**: https://arxiv.org/abs/2505.17799
- **arXiv ID**: 2505.17799v2
