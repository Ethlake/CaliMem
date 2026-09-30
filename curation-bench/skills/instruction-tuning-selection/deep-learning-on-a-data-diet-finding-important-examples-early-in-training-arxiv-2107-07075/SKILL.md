# Deep Learning on a Data Diet: Finding Important Examples Early in Training

## One-line decision
Read this card for its one decisive negative — the free version of the score, taken **at initialization, does not work**, and the paper's v2 exists because the earlier claim that it did was a software bug; do not run GraNd or EL2N as published unless you can afford `R` independent training runs over the whole pool *before* any selection is made.

## Skill metadata
- **Skill type**: training-dynamics scoring for pruning a labelled pool
- **Paper kind**: operational-method (two pruning scores), with the v1→v2 correction turning part of it into a negative result
- **Actionability**: low for the ranking use — every working configuration costs several full-pool training runs; only a byproduct variant over already-selected rows is cheap
- **Evidence quality**: full_paper

## Goal
Score each training example by how much it can influence the loss of every other example, using only local information from **early** in training, then prune the low-scoring examples and retrain from scratch on what is left.

## Problem signature
- Modality: **image classification**, `K` classes, one-hot labels. Not text, not generation.
- Data state: labelled pool. No judge, no ratings.
- Datasets tested: CIFAR-10, CIFAR-100, CINIC-10 (App. B.2 merges CINIC-10's train and validation into **180,000** images, test **90,000**). Metric is test-set classification accuracy throughout.
- Architectures: **ResNet18-v1, ResNet50-v1, VGG13**, in low-resolution variants (the 7x7 stride-2 conv and 3x3 stride-2 max-pool replaced by a single 3x3 stride-1 conv). No parameter counts are stated and nothing is a language model.
- Keep-fractions evaluated: **50%** (CIFAR-10), **60%** (CINIC-10) and **75%** (CIFAR-100) in Fig. 1's fixed-size row; App. E.3 sweeps `n` = 20–60% (CIFAR-10/VGG13) and 10–30% (CIFAR-100/ResNet18). **Nothing below 10% is evaluated**, and the paper reports "a sharp drop in performance" as fractions get extreme.
- Training regime (App. B.2): SGD, lr **0.1**, Nesterov momentum **0.9**, weight decay **0.0005**; batch **128** (CIFAR) / **256** (CINIC-10); lr divided by **5** at epochs **60, 120, 160**; **200 epochs** total = 78,000 steps (CIFAR) / 140,600 steps (CINIC-10). The step count is held fixed when pruning, so a pruned run does *more* epochs, not fewer updates.
- **Pool size is never varied**: architecture, hyperparameters and keep-fraction are swept with the dataset held fixed, and CINIC-10 is a different distribution rather than a scaling arm. There is no pool-size scaling curve and no claim about one.
- Compute reported (App. B.1): a single 16GB NVIDIA Tesla V100; the whole project consumed **~15,000 GPU hours**.

## Use when
- You have already paid for many training runs on the same dataset and want a ranking as a side effect. App. E.4 is the only affordable-shaped result in the paper: EL2N averaged over the **9** networks of a hyperparameter grid (lr ∈ {0.2, 0.1, 0.05} x wd ∈ {0.001, 0.0005, 0.0001}) performed as well as EL2N averaged over 9 optimally-tuned networks — "we essentially get EL2N scores for the price of one forward pass through the whole dataset."
- You want a label-noise detector. App. F.2: corrupted-label examples get systematically higher EL2N scores, and an example's score rises after its label is corrupted.
- Your keep-fraction is inside the paper's band (25–75%) and your task is vision classification.

## Do not use when
- You cannot afford to train the model many times before selecting. Every usable score in this paper is an expectation over **10 independent training runs** taken 10–20 epochs in.
- You want the score at initialization. §3: "In all settings, GraNd scores can be computed at initialization and used to select a training subset. Unfortunately, the scores at initialization do not perform well." The v1 claim to the contrary was withdrawn — a Flax v0.3.3 bug identified by Kirsch (arXiv:2303.14753) meant "the results for the GraNd score computed at initialization were miscalculated, and subsequent conclusions about pruning at initialization were erroneous."
- Your keep-fraction is extreme. §3: "at extreme levels of pruning with either EL2N or GraNd scores, we observe a sharp drop in performance," hypothesised as bad coverage — "an entire subpopulation of significant size that is present in the test data is now excluded." Nor should you keep only the top of the ranking on noisy data; §4 refutes exactly that (`## Failure modes`).

## Required inputs
- **pool** with one-hot labels `y ∈ {0,1}^K`.
- **`R` independently initialised training runs** on the full pool, each carried to epoch `T`. Paper: `R = 10`, `T ∈ {10, 20}` out of 200.
- For **EL2N**: the softmax output `p(w_T, x)` for every row in every run — one forward pass per run at epoch `T`.
- For **GraNd**: the **per-example loss gradient norm** for every row in every run, which carries the batch-size-1 backward cost profile of the influence-selection family.
- Evaluation is a **fresh** retrain: "we train new randomly initialized models with different seeds from those used to calculate the scores."

## Optional inputs
- **an existing grid of trained networks** — App. E.4 reuses a hyperparameter search instead of training scoring runs for the purpose.
- **a validation set**, needed only for the sliding-window variant, and it must share the pool's label distribution.
- **a corruption indicator**, if you want to exploit the score as a label-noise detector rather than as a selector.

## Outputs
- **a per-row scalar** (EL2N or GraNd), averaged over the `R` runs.
- **a keep/drop partition** of the pool at the chosen fraction — or, in the sliding-window variant, a keep band with a drop region at *both* ends.
- **a noise signal**: rows whose scores sit at the very top are enriched in corrupted labels.

## Assumptions and prerequisites
- The score requires the model to have trained on the row. It is undefined for rows the scoring runs never saw, which is why the pool and the training set have to be the same set.
- The score is a property of the dataset rather than of the network **within one dataset** — E.2/E.3 support architecture transfer on the same data and nothing wider. It licenses no transfer across modalities or across objectives.
- GraNd's bound is one-sided. Footnote 3: "examples with large scores may have gradients that cancel out and do not contribute much, meaning that this upper bound is loose." A high score does not imply influence.

## Procedure
1. **Train `R` networks from independent random initializations on the full pool**
   Action: Paper uses `R` = 10, all on the complete unpruned pool.
   Why: App. E.1 — "This turns out to be essential for successful pruning using the scores." A single run's GraNd correlates with the 10-run average at Spearman **≈ 0.75** and selects "significantly" worse.
   Note: 10–20 runs suffice; more adds "insignificant additional benefit". Below 10 you are outside the configuration every result in the paper was measured in.
2. **Stop each run at epoch `T`**
   Action: **Epoch 20** for the main pruning results; **epoch 10** for the noise and sliding-window results. Both out of a 200-epoch schedule, i.e. 5–10% of training.
   Why: The claim is that the ranking is legible *early*, long before convergence.
   Note: The score is not usable before training starts — at initialization it does not work at all. For contrast the paper cites the forgetting-score baseline as needing far more: Spearman between early and late forgetting scores is "good after about 25 epochs and stabilizes after 75 epochs".
3. **Compute the score, and prefer the cheap one**
   Action: `EL2N_T(x,y) = E‖ p(w_T, x) − y ‖₂` (Def. 2.3 / Eq. 9) — the L2 norm of predicted class probabilities minus the one-hot label, expectation over the `R` runs. One forward pass per run, no backward pass.
   Why: GraNd, `χ_T(x,y) = E_{w_T} ‖ g_T(x,y) ‖₂` (Def. 2.1, expanded in Eq. 8 as `E‖ Σ_k ( p(w_T,x)^(k) − y_k ) ψ_T^(k)(x) ‖₂`), is the quantity the theory is about, and EL2N is its cheap approximation. §2.2: when the logit gradients are roughly orthogonal and of similar size the two coincide, and "this approximation becomes accurate after a few epochs of training".
   Note: So past the first few epochs the extra per-example backward pass buys little. EL2N is the half worth carrying.
4. **Prune**
   Action: Sort ascending by score, drop the lowest-scoring fraction, keep the rest.
   Why: Low score means the example carries little error signal at epoch `T`.
   Note: Hold the *step* count fixed rather than the epoch count, as the paper does, or you are comparing two different training budgets rather than two datasets.
5. **Use the sliding window instead of top-k when the data may be noisy**
   Action: Sort ascending; drop an `offset` fraction from the bottom; keep the next `P`%; drop everything above.
   Why: §4 measured plain top-k as suboptimal — the very highest-scoring rows are outliers and mislabels.
   Note: Two hyperparameters, both tuned on a validation set, and the effect they exploit is regime-dependent (it vanishes at a milder keep-fraction).
6. **Retrain from scratch on the kept subset**
   Action: Fresh seeds, different from the scoring runs; step count and lr schedule unchanged.
   Why: Reusing a scoring checkpoint would evaluate a model that has already seen the pruned rows.
   Note: This retrain is the only thing that validates the score — the ranking itself has no self-check.

## Parameters to set
- **`T` (scoring epoch)** — Role: when the score is read. How to set: early, but not at zero. Default/range: **epoch 20 of 200** for pruning, **epoch 10 of 200** for the noise analysis. Effect: the decisive cost parameter; at initialization the score does not work in any configuration.
- **`R` (independent initializations)** — Role: how many runs the score is averaged over. How to set: treat as mandatory, not a refinement. Default/range: 10; "averaging over 10–20 runs suffices". Effect: below 10 you are ranking initialization noise — Spearman ≈ 0.75 against the 10-run average.
- **keep-fraction** — Role: how much survives the prune. How to set: stay inside the tested band. Default/range: 50/60/75% headline; swept 10–60%. Effect: non-monotone conclusions — the drop-the-top finding appears at 40% and disappears at 50%, and extreme fractions collapse.
- **`offset`** (sliding window) — Role: how much of the *top* is discarded. How to set: tune on a validation set. Default/range: on a 40% CIFAR-10 subset scored at epoch 10 the optimal window excludes approximately **500** of the highest-scoring rows; with 10% randomized labels "the optimal window shifts and excludes a higher number of examples". Effect: the noisier the labels, the more of the top must go.
- **step budget** — Role: what is held fixed across pruning levels. How to set: hold steps, not epochs. Default/range: as published. Effect: pruning buys *more epochs over less data*, not fewer updates; changing this silently changes the comparison.

## Validation checks
- **Reproduce the initialization negative first, because it is the cheapest thing here and it decides everything else.** Compute the epoch-0 score on a few thousand rows with the untrained model and select by it; the paper predicts it will not beat random. That costs one forward pass, not a training run, and it converges with the influence-selection family's own finding that base-model gradients without warmup are worth nothing.
- If you compute any single-run score, measure its Spearman against a second run's score on the same rows — the paper's number is **≈ 0.75** for GraNd on CIFAR-10, and below that you are ranking noise. Report the top-`k`% overlap of the two rankings as well, because global rank correlation is not tail agreement and the tail is what selects.
- Check the label-independence control (App. D): if a label-*free* variant of your score selects as well as the label-dependent one, the score is measuring input difficulty, not error, and the paper's mechanism is absent.
- Correlate the score with response token count. An L2 error norm accumulated over answer tokens grows with length by construction, and on a pool with a wide length spread that alone can dominate the ranking.

## Failure modes
- **The top of the ranking is not the best data.** §4: the optimal sliding window on a 40% CIFAR-10 subset **excludes ~500 of the highest-scoring rows**, and the exclusion grows with label noise. "Training with only the highest-scoring samples may not be optimal, especially when there is label noise ... without a validation set, one should be cautious in excluding high-score examples." A naive top-k is the configuration the paper measured as suboptimal.
- **Thin selections lose coverage.** "At extreme levels of pruning ... a sharp drop in performance," attributed to whole subpopulations dropping out.
- **Scores at initialization do not work, and the v1 result saying they did was a bug.** This is the shortcut everyone reaches for, closed by the authors themselves in v2.
- **Single-run scores are unreliable by the authors' own measurement** (Spearman ≈ 0.75; averaging 10–20 runs is "essential"). Every cheap version of this method is a single run.
- **The finding is regime-dependent, not absolute.** App. F.1: keep 50% instead of 40% and the drop-the-top effect vanishes entirely. Conclusions here move with the keep-fraction.
- **The sliding window needs a validation set** with the pool's label distribution, and tuning its two hyperparameters costs training runs of its own.
- **Neither score is a general "importance" quantity.** EL2N is uncorrelated with memorization (App. G) — it is an error norm at one moment of training — and GraNd's bound is one-sided (footnote 3), so a high score does not imply influence.

## Adaptation notes for instruction data selection
- **EL2N has a clean but length-coupled text form.** With a one-hot target over the vocabulary at each answer position `t`, `‖p_t − y_t‖₂ = sqrt( (1 − p_t[gold])² + Σ_{k≠gold} p_t[k]² )`, computable from logits in a forward pass you already run — the sum of squared probabilities needs no materialised vocabulary-length vector per position. The problem is aggregation: summing over answer tokens makes long responses score high mechanically. Use the **mean** over answer positions and gate on Spearman against response token count.
- **GraNd has no affordable text form.** Per-example gradient norms over a large instruction pool is the influence-selection cost profile, and its cheap no-warmup variant has already been measured as no better than random. Treat GraNd as closed and carry only EL2N.
- **The genuinely portable idea, marked clearly as an untested adaptation**: if your workflow trains a model on each selected subset anyway, an EL2N-style error norm over *those* rows is nearly free at each epoch end. App. E.4 is the closest thing in the paper to an endorsement — scores harvested from networks trained for another purpose worked as well as purpose-trained ones. **That is a result about reusing full-dataset vision runs. It is not a result about a decoder LM, LoRA, next-token targets, or scores transferred across different training subsets.**
- **What the byproduct can and cannot do.** It ranks the rows a run actually trained on. It says nothing about the rest of the pool, because the score requires the model to have seen the row. Scoring a whole pool this way needs `pool_size / subset_size` disjoint runs, and with `R` = 1 you sit below the paper's stated averaging floor, so cross-run comparisons carry the ≈0.75-Spearman caveat *plus* an uncontrolled change of training set.
- **The one prediction worth testing for free is the drop-the-top rule.** §4 says the very highest-error rows are outliers and noise. On an instruction pool the highest-EL2N rows are predictable — refusals whose responses the base model assigns very low probability, non-Latin-script multilingual rows, and heavily formatted derivations — which is largely the slice academic benchmarks do not measure. The paper's rule and an off-target-source filter point at the same rows from opposite directions, and the source filter reaches them without any score at all.
- **Row budget is not token budget.** An error-norm ranking that drifts with length changes the training token count of a fixed row budget by a large factor, which moves the effective LR schedule as well as the data. Multi-turn rows additionally need the target fixed to the final assistant message, or excluding.

## Implementation notes
- **Reported compute**: a single 16GB Tesla V100; the whole project consumed ~15,000 GPU hours.
- **The scaling rule for the published score**: `R` x `T` pool-epochs of training before any selection exists, plus one scoring forward pass per run. At the published `R` = 10, `T` = 20 that is **200 pool-epochs**. Stripped past everything the paper says is required — `R` = 1, `T` = 1 — it is still one full training epoch over the pool plus a forward pass, and the paper's own E.1 says a single run is not enough.
- **GraNd multiplies that by a per-example backward pass** at batch size 1 over every row in every run, since per-example gradients cannot be averaged over a batch.
- **The structural point, stated plainly**: a score that costs one or more training runs to obtain does not sit *alongside* the training run it would inform — it consumes it, and returns no evaluation number while it runs.
- **The byproduct variant scales the other way.** EL2N over the rows a run actually trained on costs `(subset / pool)` of one full-pool forward pass per epoch end — negligible when the subset is a small fraction — but covering the pool that way costs `pool / subset` disjoint runs. Storage is trivial either way: one float per row per run, plus a truncation flag.

## Evidence from the paper
- **The paper contains no tables.** Every accuracy curve is a rendered figure without alt text, so the per-point accuracies in Figs. 1, 2, 9–14 and 16 are not recoverable and none are reconstructed here. Reporting protocol: 4 independent runs per plotted point, mean plus 16th–84th percentile band.
- Headline: EL2N at epoch 20, keeping the top-scoring **50%** of CIFAR-10, trains "without any loss in test accuracy" — the abstract says "while slightly improving" it. On CIFAR-100 at a 25% prune the paper says a **1% drop** in §1 and "without any loss" in §1.1; the two sentences disagree and are recorded as printed rather than reconciled. The claimed band is explicitly intermediate: "for a wide range of intermediate pruning levels, training on the highest scores performs on par with or better than training on the full dataset," but "at extreme levels of pruning ... we observe a sharp drop in performance."
- **The top of the ranking is not the best data.** On a 40% CIFAR-10 subset with epoch-10 scores, sliding the kept window to higher percentiles helps "except when the window includes examples with the very highest scores"; the optimum excludes ~500 rows, and 10% randomized labels magnify the effect. At a 50% keep-fraction the effect disappears entirely — the conclusion moves with the regime.
- **Scores at initialization do not work**, and that is the v2 correction. The label-*independent* variants of App. D, computed at init and at epoch 20 and used to prune the lowest-scoring half, likewise fail: "Only the label-dependent scores perform significantly better than the random baseline."
- **Averaging over initializations is essential, not a refinement.** A single run's GraNd correlates with the 10-run average at Spearman ≈ 0.75 and selects significantly worse; 10–20 runs suffice and more adds nothing.
- The score travels across architectures on the same dataset — ResNet18-scored EL2N gives "identical" final accuracies when training VGG13, and depth has "a small effect" — but it does not measure memorization: EL2N and per-example memorization values "do not appear to be correlated". EL2N at epoch 20 and forgetting scores at epoch 200 have the highest rank correlation of the pairs compared, though the coefficient itself is figure-only.

## Source paper
- **Title**: Deep Learning on a Data Diet: Finding Important Examples Early in Training
- **Year**: 2021 (v1 15 Jul 2021), **v2 28 Mar 2023** — read v2; it "supersedes the published NeurIPS 2021 version" and corrects the pruning-at-initialization results
- **Venue**: NeurIPS 34 (2021); **Paper ID**: arxiv-2107.07075v2
- **URL**: https://arxiv.org/abs/2107.07075
- **Full text read**: https://arxiv.org/html/2107.07075v2 (raw HTML, tag-stripped; **the paper has no tables** and all quantitative results are rendered figures without alt text)
- **Correction reference cited by the paper**: Kirsch, "Does 'Deep Learning on a Data Diet' reproduce? Overall yes, but GraNd at Initialization does not", arXiv:2303.14753
- **Code (not read; offline container)**: https://github.com/mansheej/data_diet. **Companion cards**: `dataset-cartography-...-arxiv-2009-10795` (same family, cheaper, and it measures the thin-budget failure directly) · `less-selecting-influential-data-...-arxiv-2402-04333` (prices the per-example-gradient family and refutes the no-warmup shortcut)
