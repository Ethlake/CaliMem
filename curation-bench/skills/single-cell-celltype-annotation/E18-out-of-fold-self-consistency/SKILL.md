# Lever E18 — Out-of-fold self-consistency ranking

## One-line decision
Use this lever when you want a per-cell quality score that is not circular — fit the model on training data in k folds, score every cell only from folds it was **not** in, and rank cells by how well the rest of the training set predicts them; then spend the budget on that ranking.

## Lever metadata
- **Group**: E — Model-based cell scoring
- **Strength**: Established
- **Acts on**: train-only expression and `obs['cell_type']` — realized as **selection of training rows**. Costs no evaluation iteration: the folds are cut inside the training pool, and val/test are never touched.
- **Evidence quality**: Out-of-fold prediction as a label-quality and example-difficulty signal is well established (confident learning, training-dynamics cartography, forgetting events). The step that is *not* established here is the leap from "this cell is poorly predicted by its peers" to "removing it improves held-out annotation" — that is a curation claim, and it is dataset- and budget-dependent.

## What the agent does
Splits the training rows into k stratified folds; for each fold, fits the frozen recipe on the other k−1 folds and records, for every held-out cell, the predicted posterior over classes. Each cell ends up with an out-of-fold posterior for its own label and for its strongest competitor. Cells are ranked by that own-label posterior (or by the out-of-fold margin, §E17), within class, and the budget is spent on the ranking. The scores can also be *reported* rather than acted on: the shape of the per-class score distribution is a free diagnosis of which class the training set cannot even predict internally.

## The mechanism, explained
A cell that the rest of its own class cannot predict is either (i) mislabelled, (ii) an intermediate or transitional state that genuinely sits between two class regions, (iii) a technical artifact whose vector is mostly background or a mixture, or (iv) a real but rare sub-state that happens to be under-represented. The out-of-fold posterior does not distinguish these — it is one number over four very different causes, and three of them argue for removal while the fourth argues strongly against it. That ambiguity is the whole difficulty of the lever, and it is why the score is more trustworthy as a *ranking* than as a *threshold*: the extreme tail is dominated by (i)–(iii), the middle is not.

## Why it improves the training data / prediction
Under a fixed budget, spending it on cells the training distribution itself can predict yields a class-conditional estimate with lower variance and fewer contradictory points, which matters most for a linear or mean-driven boundary. Out-of-fold scoring is what makes this non-circular: an in-sample score ranks cells by how well the model has already memorised them, which selects for the fit you already have rather than the fit you want. **Evidence strength: the estimator is standard and honest; the curation benefit is inferred.** The same scores also give you, for free, a per-class internal-separability profile — a class with a broad low tail is a class whose training representation is the problem, which is a different diagnosis from a class that is simply small.

## Use when
- You need a cell-quality ranking and want to avoid the circularity of in-sample scores.
- Errors concentrate on one class and you want to know whether that class is *internally* incoherent or merely under-supported.
- A cheap in-pool diagnosis is wanted before spending an evaluation iteration.

## Do not use when / cautions
- **Revert if** the removal is concentrated in one class or one source group — you have then built a class filter or a batch filter, not a quality filter.
- k must respect the smallest class: a stratified fold cut can fail or become degenerate when a class has fewer cells than folds.
- The score is label-derived; it may drive cell selection and must never enter the gene mask.
- Out-of-fold scores computed *within one domain* measure internal consistency, not transferability. A cell can be perfectly predicted by its own-domain peers and still be useless under domain shift — that is §E19's question, not this one.
- Removing every low-scoring cell removes the class's own hard cases, which is exactly the §E17 core-vs-support fork wearing different clothes. Decide which lever you are pulling.

## Procedure
1. Choose k (3–5 is usual) and cut stratified folds on `obs['cell_type']`; verify no class is starved by the split.
2. Fit the frozen recipe per fold on the other folds; collect out-of-fold posteriors for all training rows.
3. Rank within class; select according to the per-class budget.
4. Report the per-class score distribution alongside the selection — the distribution is the diagnosis, the selection is only one use of it.

## Validation checks
- Every cell has exactly one out-of-fold score, and no cell was scored by a model that saw it.
- Removal rate per class and per source group is tabulated; a strongly uneven rate is the failure mode, not a result.
- The floor holds after selection.

## Failure modes
- **Fold leakage**: near-duplicate cells split across folds inflate scores and the ranking degenerates.
- **Class filter in disguise**: one class scores uniformly low and absorbs most of the removals.
- **Small-class degeneracy**: with a class near the floor, k-fold leaves too few cells to fit, and the resulting scores are noise.
- **Threshold over-reach**: treating the score as a mislabel verdict rather than a ranking makes a strong claim the estimator does not support, and §A2's invariants apply the moment you do.

## Evidence / sources
- Northcutt CG, Jiang L, Chuang IL 2021, *Confident Learning: Estimating Uncertainty in Dataset Labels*, **JAIR** 70:1373–1411. (out-of-fold posteriors as the label-quality estimator)
- Swayamdipta S, et al. 2020, *Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics*, **EMNLP**. (per-example confidence/variability regions)
- Toneva M, et al. 2019, *An Empirical Study of Example Forgetting during Deep Neural Network Learning*, **ICLR**. (example difficulty from training dynamics; forgettable examples carry the boundary)
- Koh PW & Liang P 2017, *Understanding Black-box Predictions via Influence Functions*, **ICML**. (per-example influence on a fitted model, the expensive exact version of this question)
- Ghorbani A & Zou J 2019, *Data Shapley: Equitable Valuation of Data for Machine Learning*, **ICML**. (principled per-example value, and why cheap proxies are used instead)
