# Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics

## One-line decision
Use data maps to *diagnose* the rows a run already trained on — `confidence` and `variability` fall out of that run almost for free — and think twice before using them to *rank* a large pool, because the map requires training on the pool and the paper's own budget sweep measures its selections failing to optimize below 25% of a 40K set.

## Skill metadata
- **Skill type**: per-row scoring from training dynamics, plus a three-region partition of the training set
- **Paper kind**: operational-method (data maps + region selection), with a large diagnostic component
- **Actionability**: low as published where the pool is large — the score is a statistic over a full training run; high as a byproduct diagnostic on rows already trained on, though that variant is an untested adaptation rather than a paper result
- **Evidence quality**: full_paper

## Goal
Give every training example two coordinates computed from a single training run — the mean and standard deviation of the gold-label probability across epochs — partition the dataset into easy-to-learn / ambiguous / hard-to-learn regions, and train on one region instead of on everything.

## Problem signature
- Modality: **single-label classification**. Every example has a discrete gold class `y*`, and the score is the model's probability mass on it. Not text generation.
- Data state: labelled pool, one correct answer per row. No judge, no ratings.
- Scale regime: train sizes WinoGrande 40,399 · SNLI 549,368 · MultiNLI 392,703 · QNLI 104,744. Every headline selection keeps **33%**; a budget sweep on one dataset runs 50/33/25/17/10/5/1%. Pool size itself is never varied.
- Models and evaluation: **RoBERTa-large** classifiers throughout, scored by in-distribution accuracy plus out-of-distribution sets (WSC for WinoGrande, four OOD splits for SNLI and MultiNLI, Adversarial SQuAD for QNLI). BERT-large, eSIM, LSTM and bag-of-words maps appear only as map-shape comparisons; the paper states no parameter counts.
- Compute: a single Quadro RTX 8000 per experiment; 6 epochs for WinoGrande and SNLI, 5 for MultiNLI and QNLI; batch 96 (64 for WinoGrande); lr sampled log-uniform from (5e-6, 2e-5); 3 seeds.

## Use when
- You already trained on a set and want to know **what the model found easy, ambiguous or wrong** in it: "all information required to calculate them is already available from training, without additional work or computation."
- You suspect label noise and want a detector that needs no external annotation.
- You want out-of-distribution robustness and can afford a budget near a third of the pool. That is the regime every headline number sits in.

## Do not use when
- Your budget is a small fraction of the pool. Retraining on the most-`ambiguous` top-k held up at ≥25% and hit chance level at ≤17% "despite random restarts"; the figure caption states optimization "fails when trained on small amounts (< 25%)".
- You need the score before you have trained. `confidence` is a mean over epoch-end checkpoints; there is no initialization-time version.
- Your task has no gold class. `confidence` is `p(y*|x)` and `variability` is its standard deviation; both are undefined without one.
- You want a *cheaper* run. The paper is explicit: "discovering such examples requires computing training dynamics, which involves training a model on the full dataset."

## Required inputs
- **pool** with a gold label per row.
- **a model you are willing to train on the whole pool**, for `E` epochs, from scratch.
- **`E` epoch-end checkpoints' probabilities** for every row: an `N x E` matrix of `p(y*|x)`.
- **`E` ≥ 2.** `variability` is a standard deviation over `E` samples; at `E = 1` it is identically zero and `correctness` has only two levels.

## Optional inputs
- **a pool of `easy-to-learn` rows held in reserve**, for the top-up remedy when an `ambiguous` selection fails to optimize.
- **a label-flipped copy of a sample**, which is all the noise detector needs for training data — no external annotation.
- **per-source labels**, to keep a region selection from silently becoming a composition change.

## Outputs
- **two coordinates per row** — `confidence` (mean gold-label probability across epochs) and `variability` (its standard deviation) — plus `correctness`, the fraction of epochs whose argmax was right.
- **a three-region partition** of the training set: easy-to-learn, ambiguous, hard-to-learn.
- **a noise flag per row**, from a linear classifier on `confidence` alone.

## Assumptions and prerequisites
- The scoring model is the model you care about: regions "might vary" across architectures and are "not as distinct" for weaker ones.
- The rows being scored are rows the model trained on. Every region in the paper is a subset of data the scoring model already saw for 5-6 epochs; there is no held-out-pool result anywhere in it.
- Dynamics are recorded at epoch granularity, including the first epoch. Step granularity is suggested but not measured, and "care must be taken to ignore the first few steps till optimization stabilizes."

## Procedure
1. **Train on the full pool for `E` epochs**
   Action: run a standard training job; nothing about the recipe changes.
   Why: the coordinates are statistics over that run, so the run is the measurement.
   Note: `E = 6` for the larger two datasets, `E = 5` for the others.
2. **Record `p_θ(e)(y*_i | x_i)` for every row at the end of every epoch**
   Action: store an `N x E` matrix; all epochs including the first were used.
   Why: everything downstream is a statistic over this matrix.
   Note: logging per-example loss inside the training forward pass gets the same information for one scalar per row, at the price of mid-epoch staggered weights rather than epoch-end weights.
3. **Compute the three measures**
   Action: `confidence` `μ̂_i = (1/E) Σ_e p_θ(e)(y*_i | x_i)`; `variability` `σ̂_i = sqrt( Σ_e (p_θ(e)(y*_i | x_i) − μ̂_i)² / E )`, the population standard deviation dividing by `E`, not `E−1`; `correctness`, the fraction of the `E` epochs whose argmax was right, with `1+E` possible values.
   Why: `confidence` carries most of the information, `variability` defines the best-performing region, and `correctness` is the colouring that makes the regions visible.
   Note: `confidence` is a mean over a probability, so anything changing the number of scored tokens or classes changes its scale; at `E = 2`, `variability` is `|p_1 − p_2| / 2`, a single difference rather than a spread, and `correctness` has three levels.
4. **Select a region**
   Action: `ambiguous` = top-k by `variability`; `hard-to-learn` = bottom-k by `confidence`; `easy-to-learn` = top-k by `confidence` at low `variability`. The paper's k is 33% of train.
   Why: the three regions behave differently, and only two of them beat random.
   Note: selecting what the model is confident and decisive about is the configuration the paper measured as *worse* than random.
5. **Retrain from scratch on the region**
   Action: retune hyperparameters for the smaller training set.
   Why: the region is a different-sized dataset, not the same one filtered.
   Note: the paper retuned explicitly; carrying the full-data schedule over is a confound.
6. **If the run fails to converge, add easy-to-learn rows**
   Action: replace about a tenth of the region with `easy-to-learn` rows.
   Why: an ambiguous-only selection has no optimization floor.
   Note: "with too many replacements, performance starts decreasing again" — the remedy has an interior optimum.
7. **(Optional) Detect noise**
   Action: fit a linear classifier on `confidence` alone, trained on a balanced set of label-flipped versus clean rows, then run it over the pool's original dynamics.
   Why: the flip step needs no external labels, only a permutation of existing labels.
   Note: removing the flagged rows and retraining "did not yield a large difference in performance".

## Parameters to set
- **`E`** — Role: how many epochs the dynamics average over. How to set: as few as the statistic tolerates, since it drives the entire cost. Default/range: 6 and 5 in the paper; 2 is the floor at which `variability` exists at all. Effect: cost is linear in `E`, and `correctness` has only `1+E` levels.
- **granularity** — Role: epoch-end versus step-level dynamics. How to set: epoch-end is what was measured. Default/range: epoch granularity with late burn-out. Effect: step granularity "might enable more efficient computation of the same" but is suggested, not measured.
- **early burn-out** — Role: stopping before convergence to cut cost. How to set: only with a correlation check against the converged measures. Default/range: reported to "correlate well" with the converged values. Effect: the correlation value exists only as a rendered figure and is not recoverable.
- **region and k** — Role: which slice to train on and how big. How to set: `ambiguous` at 33% is the paper's best configuration on every dataset. Default/range: 33%; the sweep runs 50% down to 1%. Effect: below 25% the selection stops optimizing on the one dataset where it was swept.
- **easy-to-learn top-up fraction** — Role: the optimization floor for an ambiguous selection. How to set: start at one tenth. Default/range: one tenth in the single measured case. Effect: too much and the gain reverses.

## Validation checks
- Before believing any region, plot the map for the rows you just trained on: `confidence` versus `variability`, coloured by `correctness`. The claim is that three regions separate; if the map has no visible structure in your setup, the mechanism does not exist there and nothing downstream is worth running. At small `E`, report how many distinct `correctness` levels you actually have before treating it as a ranking.
- Reproduce the negative control: a high-`confidence` selection should *underperform* a same-size random subset. If it does not, your score is not measuring what this paper's score measures.
- Check seed stability on your own setup before trusting a single run's map. The paper's Pearson ≥ 0.75 was five seeds on the *same* training set, and does not cover maps built from different training subsets.
- Correlate `confidence` with response or example length on the selected rows. A mean per-token probability is exposed to length the same way a loss ratio is.

## Failure modes
- **Optimization failure at thin budgets, measured.** The most-`ambiguous` selection trains to chance below 17% of a 40K set, while same-size random subsets still learn.
- **Ambiguous-only selections lack an optimization floor.** The paper's fix is to put easy rows back; a pure top-`variability` selection is the configuration measured as failing.
- **The intuitive selections are refuted.** Keeping what the model is confident about, and keeping what it gets right, both score *below* random in distribution.
- **The map is model-dependent, and the paper says so.** Regions "might vary" across architectures and are "not as distinct" for weaker ones.
- **`variability` carries less information than it looks.** Once `confidence` is known it "does not provide much information" about human agreement, and it matches a dropout-based estimate at only r ≈ 0.39.
- **Noise detection bootstraps from synthetic flips**, and removing the rows it flags did not change performance much. All the region comparisons are best-of-3 or 3-seed means, so a single-run reproduction is a weaker measurement than the numbers it is compared against.

## Adaptation notes for instruction data selection
- **There is no gold class, so both coordinates must be redefined.** The natural substitute: `p(y*|x)` becomes the per-token gold probability of the assistant response, `exp(−L_i)` where `L_i` is the mean cross-entropy over the answer tokens, evaluated at each epoch end; `correctness` becomes teacher-forced greedy token accuracy. Neither is the paper's statistic; both are the obvious lift and neither has been measured on generation. Multi-turn rows additionally need `y*` fixed to the final assistant message, or excluding.
- **The redefinition reintroduces a length confound.** A mean over answer tokens drifts with response length on a pool with a wide per-source length spread. Gate it: Spearman between `confidence` and response tokens on a sample, and stratify if |ρ| exceeds ~0.3.
- **The portable idea is the byproduct map, and it is an untested adaptation.** The measures require no computation beyond training and step granularity is permitted, so the map of the rows a run just trained on is nearly free. The paper never tests this on generation, never under a parameter-efficient adapter, and never tests scores transferred across different training subsets.
- **What the byproduct can and cannot answer.** It diagnoses which of the trained rows the model found easy, ambiguous or persistently wrong — a real diagnosis of a null result, at almost no cost. It **cannot rank rows the model never trained on**; the score does not exist for them. "Score the pool as a byproduct" is a proposal to run one training pass per pool-sized slice. And maps from different runs are not comparable: each comes from a different model state, while the paper's stability evidence was measured with the training set held fixed.
- **Composition still dominates.** The map has no notion of which source targets which objective, and an `ambiguous` top-k will fill with whatever the model finds maximally unstable — refusal data and non-Latin-script rows among them. Apply a source filter before reading any region.
- **The one testable prediction that is cheap** is the easy-to-learn top-up: if a selection trains poorly, replace about a tenth of it with easy rows. If adding easy rows helps and adding more hurts, that is the shape the paper measured.

## Implementation notes
- **The score is defined as a statistic over epoch-end checkpoints, so producing it over a pool means training on that pool.** Cost scales as `E` full training epochs over the pool plus `E` scoring passes; one fwd+bwd epoch is roughly 3x a forward pass over the same rows.
- **Cost is linear in `E`, and `E` has a hard floor of 2** if `variability` is wanted at all; `E = 1` yields `confidence` only. A run spent producing the score returns no evaluation numbers while it runs, so it competes directly with the run it would inform.
- **The byproduct variant is a different order entirely.** Where a run already trains on the selected rows, both coordinates fall out of it: an epoch-end scoring pass costs one forward pass per row per epoch, and logging per-example answer loss inside the training forward pass instead costs one scalar per row — at the price of measuring mid-epoch staggered weights rather than epoch-end weights.
- **Coverage is the catch for the byproduct.** Each run scores only the rows it trained on, so covering a whole pool at a fixed per-run budget takes `pool_size / budget` runs, and those maps come from different model states.

## Evidence from the paper
- The two coordinates come free from a training run: "all information required to calculate them is already available from training, without additional work or computation."
- At a 33% budget the `ambiguous` region beat a same-size random subset both in and out of distribution on every dataset tested, and beat 100%-data training out of distribution; `hard-to-learn` was the second-best region.
- **The intuitive selections are refuted.** High-`confidence`, high-`correctness` and low-`variability` selections all scored *below* the random baseline in distribution — "The only selection methods that underperform the random baseline are forgetting, and the ones where we select data the model is highly confident and decisive about."
- **The selection has an optimization floor.** Sweeping the `ambiguous` budget at 50/33/25/17/10/5/1%, performance held at ≥25% and hit chance level at ≤17% "despite random restarts", while same-size random subsets still learned, "eventually failing at 1%". Replacing about a tenth of a failing selection with `easy-to-learn` rows recovered it, and further replacement hurt again.
- **The map detects label noise.** A linear classifier on `confidence` alone reached 100% F1 on a synthetic flipped-label check; on real data, human re-annotation found 67% of one dataset's predicted-noisy rows mislabelled or ambiguous against 13% of predicted-clean (76% versus 4% on another). Retraining after removing them "did not yield a large difference in performance".
- **The map is model-dependent and only moderately stable.** Regions "might vary" across architectures and are "not as distinct" for weaker ones; across five seeds on a fixed training set the average Pearson between runs is ≥0.75, while against a dropout-based estimate `confidence` correlates at r ≈ 0.45 and `variability` at r ≈ 0.39. The two axes are not equally informative: once `confidence` is known, `variability` "does not provide much information" about human agreement.

## Source paper
- **Title**: Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics
- **Year**: 2020 (v1 22 Sep 2020, v2 15 Oct 2020)
- **Venue**: EMNLP 2020
- **Paper ID**: arxiv-2009.10795v2
- **URL**: https://arxiv.org/abs/2009.10795
- **Full text read**: https://arxiv.org/html/2009.10795 (tables re-extracted cell-by-cell from raw HTML, not from a summarizer)
- **Code**: https://github.com/allenai/cartography
- **Not recoverable from the HTML**: the budget-sweep accuracies (Fig. 3) and the early-burn-out correlation (Fig. 6) are rendered images with no alt text.
