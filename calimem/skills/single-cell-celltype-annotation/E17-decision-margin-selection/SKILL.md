# Lever E17 — Decision-margin selection (prototype core vs boundary support)

## One-line decision
Use this lever when you must spend a fixed cell budget and want the kept cells chosen by *how they sit relative to the decision boundary* rather than by any biological property — score every training cell by its margin (own-class evidence minus best competing-class evidence), then keep the high-margin core, the low-margin support, or a mixture, according to what the frozen model actually needs.

## Lever metadata
- **Group**: E — Model-based cell scoring
- **Strength**: Established
- **Acts on**: train-only expression, `obs['cell_type']` (as the score's reference label, never rewritten), and any grouping axis you choose to stratify within — realized as **selection of training rows**. The score is label-derived, so it may drive *cell* selection but must never enter `var['curation_selected']`.
- **Evidence quality**: Margin as a measure of example importance is long established in the SVM and active-learning literature, and prototype/condensed selection is a classical, surveyed family. What is *not* established is which end of the margin distribution helps a given frozen classifier on a reference-based annotation task — that is dataset- and model-dependent and must be measured, not assumed.

## What the agent does
Computes, for each training cell, a scalar margin under a model fitted on training data only. Two cheap realizations: (a) a **centroid margin** — distance to the nearest other-class centroid minus distance to its own class centroid, in some chosen representation; (b) a **posterior margin** — the fitted probability of the cell's own label minus the highest probability among the other labels, taken out-of-fold so the cell does not score itself (see §E18). Cells are then ranked within class and the budget is spent on one end of the ranking, the other end, or a stratified mixture. Everything is a row selection; expression is never touched.

## The mechanism, explained
A fitted linear boundary is determined by a small subset of the training set. Cells deep inside a class region are consistent with a large family of boundaries and constrain the fit weakly; cells near the boundary constrain it sharply — and are also the cells most likely to be mislabelled, doublets, or intermediate states. High-margin cells give a clean, low-variance estimate of where each class *is*; low-margin cells give a high-information, high-variance estimate of where classes *separate*. Which of those two the model needs is not a biological question and cannot be read off the data — it depends on how the boundary is estimated (a large-margin hinge loss leans on support cells; a centroid- or mean-driven fit leans on core cells) and on how much the query domain has shifted (a shifted query makes the source-domain boundary cells partly irrelevant, so a clean core can transfer better than a sharp but source-specific boundary).

## Why it improves the training data / prediction
Under a fixed budget, every cell you keep displaces another. Margin ranking makes that trade explicit in the model's own currency instead of a biological proxy: you are choosing between *precision about class location* and *precision about class separation*. On a cross-domain task, keeping the core often removes exactly the source-specific, ambiguous cells that anchor the boundary to the training technology; on a within-domain task, discarding the support cells can blunt a boundary that was already correct. **Evidence strength: the ranking is principled and cheap; the direction is an empirical question on each task.** Because the two directions are opposite, this lever is a genuine fork, and testing one end tells you a lot about the other.

## Use when
- The budget forces you to drop a large fraction of an abundant class and random dropping is the current default.
- Errors concentrate on one confusable class pair, so which cells define that pair's boundary matters.
- A composition lever has been settled and the open question is *which* cells fill each class quota.

## Do not use when / cautions
- **Revert if** the kept set collapses a class's within-class variance to the point that a genuinely multimodal class (a lineage with two states) is represented by one mode only.
- The score is label-derived. Using it to select cells is legitimate; letting it touch the gene mask is not.
- A margin computed in-sample is optimistic and ranks cells by how well the model already fits them; compute it out-of-fold (§E18) or accept that the ranking is partly circular.
- Do not read "low margin" as "mislabelled". The two overlap but are not the same claim, and excluding cells on a mislabel claim is §A2's question, with §A2's constraints.
- Applying one global threshold across classes hands most of the cuts to whichever class happens to have the widest margin distribution. Rank within class.

## Procedure
1. Choose a representation and a distance/probability (see §E21 — the choice matters more than it looks).
2. Fit on training rows only; obtain per-cell own-class and best-other-class evidence.
3. Form the margin, rank **within each `cell_type`**, and apply the per-class budget from your composition lever.
4. Record the direction you took (core or support) and the fraction kept, so the opposite end can be tested as a distinct probe.

## Validation checks
- Per-class kept counts match the intended allocation exactly, and the support floor holds.
- The kept set's within-class spread is reported, not just its size — a collapse to a single mode is visible here before it is visible in the score.
- The margin distribution per class is inspected once: a class whose margins are nearly constant carries no ranking signal, and selecting on it is equivalent to selecting at random.

## Failure modes
- **Circularity**: an in-sample margin selects the cells the model already handles, which trivially improves training fit and can leave the boundary untested.
- **Mode collapse**: aggressive core selection removes a real sub-population and the class becomes unrecognisable in the query domain.
- **Class-coupled thresholds**: a global cut removes the low-margin end of the hardest class, which is usually the class the metric is already failing on.
- **Score drift**: the margin depends on the model used to compute it; a score computed once and reused after the composition changes is stale.

## Evidence / sources
- Tong S & Koller D 2001, *Support Vector Machine Active Learning with Applications to Text Classification*, **JMLR** 2:45–66. (margin as the informative-example criterion)
- Hart PE 1968, *The condensed nearest neighbor rule*, **IEEE Transactions on Information Theory** 14(3):515–516. (classical boundary-preserving subset selection)
- Garcia S, Derrac J, Cano JR, Herrera F 2012, *Prototype Selection for Nearest Neighbor Classification: Taxonomy and Empirical Study*, **IEEE TPAMI** 34(3):417–435. (the core-vs-boundary families, surveyed)
- Swayamdipta S, et al. 2020, *Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics*, **EMNLP**. (easy / ambiguous / hard regions and what each contributes)
- Abdelaal T, et al. 2019, *A comparison of automatic cell identification methods for single-cell RNA sequencing data*, **Genome Biology** 20:194. (where reference-based annotation degrades across platforms)
