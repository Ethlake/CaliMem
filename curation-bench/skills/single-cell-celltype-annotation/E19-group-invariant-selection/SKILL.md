# Lever E19 — Group-invariant / transfer-scored selection

## One-line decision
Use this lever when the task is a transfer task and the training pool contains more than one group (batch, protocol, donor, study) — score each cell by whether a model fitted on the *other* groups still predicts it correctly, and spend the budget on the cells whose evidence survives a domain change instead of the cells that merely fit their own group.

## Lever metadata
- **Group**: E — Model-based cell scoring
- **Strength**: Core
- **Acts on**: train-only expression, `obs['cell_type']`, and one grouping axis in `obs` (`batch` / `protocol` / `donor` / `study`) — realized as **selection of training rows**. Requires the chosen axis to actually vary in the training pool; verify before assuming it does.
- **Evidence quality**: The premise — that a model's error concentrates where source-specific structure was learned — is the standard framing of domain adaptation and group robustness, and it is measurable within the training pool at no evaluation cost. The step that is not established is that *dropping* group-specific cells (rather than reweighting or regularising, which the frozen recipe forbids) is the right response under a fixed budget.

## What the agent does
Chooses a grouping variable that varies inside the training pool, holds out one group at a time, fits the frozen recipe on the remaining groups, and records for each held-out cell whether it is still correctly classified and with what margin. A cell's score is its accuracy or margin under *foreign* groups. Cells are then ranked within class and the budget goes to the cells that transfer. A weaker but cheaper variant scores cells by how much their prediction *changes* between group-held-out fits, using stability rather than correctness.

## The mechanism, explained
When training and evaluation come from different technologies, protocols, or studies, part of every training cell's vector is the assay and part is the biology. A fitted linear boundary cannot tell them apart; it uses whatever separates the classes in the data it was given, and if a class happens to be concentrated in one group, the cheapest separating direction is the group, not the class. Leave-one-group-out turns that failure into a measurement: a cell that a foreign-group model still places correctly is a cell whose class evidence does not depend on its own group's idiosyncrasies. Selecting on that score is selecting for the part of the signal that has already been shown to cross at least one domain boundary — which is the closest in-pool analogue of the boundary the evaluation will actually ask the model to cross.

## Why it improves the training data / prediction
A random or biology-motivated subset preserves the source-specific directions in proportion to how common they are. A transfer-scored subset preferentially removes them, so the fitted boundary rests on evidence that has survived a shift. This matters most exactly where reference-based annotation is known to degrade — across platforms — and it is the only lever in this set whose scoring criterion is the same *kind* of quantity the benchmark measures. **Evidence strength: the framing is standard; the fixed-budget row-selection realization is a heuristic.** Note the honest limit: the training pool's internal group gap is usually smaller than the train-to-query gap, so this score is a lower bound on the invariance you need, not a guarantee.

## Use when
- Train and evaluation differ by technology, protocol, or study, and at least one grouping axis varies within training.
- A class is unevenly distributed across groups, so "class" and "group" are partly the same variable.
- You have a candidate cell-scoring lever and want the version of it that is scored across a domain change rather than within one.

## Do not use when / cautions
- **Verify the axis varies.** If the training pool is one study and one protocol, only the batch axis is live; if a class sits almost entirely in one group, leaving that group out leaves that class unfittable and its scores are meaningless.
- **Revert if** the selection strips a class that is genuinely group-specific — some populations really are present in only one donor or run, and removing them because they do not transfer removes the class.
- A group with very few cells produces an unstable foreign-group model and therefore unstable scores; report per-group fold sizes.
- The score is label-derived and group-derived; it may drive cell selection and must never enter the gene mask.
- Invariance is not the objective — accuracy is. A perfectly invariant but weak subset can lose to a less invariant, stronger one; this lever trades one for the other and the trade must be measured.

## Procedure
1. Tabulate `cell_type × group` first; note any class concentrated in one group, since that class's scores will be unreliable.
2. For each group g: fit on all groups except g, predict the cells of g, store own-label correctness and margin.
3. Rank within class by the foreign-group score; apply the per-class budget.
4. Record which axis was used — batch, protocol, and donor are different claims about what must be survived.

## Validation checks
- Every cell scored exactly once, by a model that did not see its group.
- Per-group and per-class retention tabulated; a group that loses almost all its cells has become a filtered source, which is §B5/§B6's question and should be recognised as such.
- The floor holds; classes concentrated in one group are checked individually.

## Failure modes
- **Degenerate folds**: a class absent from the training side of a fold makes its held-out cells unclassifiable and pushes them all to the bottom of the ranking.
- **Source filter in disguise**: the selection quietly reduces to "keep the majority group", which is a composition change with a scoring story attached.
- **Over-invariance**: only the most generic cells survive, class regions shrink toward the global mean, and the boundary loses the resolution it needed.
- **Wrong axis**: scoring across batches when the real shift is across protocols measures the wrong invariance and can look like a win in-pool while doing nothing on the query.

## Evidence / sources
- Ben-David S, Blitzer J, Crammer K, Kulesza A, Pereira F, Vaughan JW 2010, *A theory of learning from different domains*, **Machine Learning** 79:151–175. (why source-specific structure costs you under shift)
- Sagawa S, Koh PW, Hashimoto TB, Liang P 2020, *Distributionally Robust Neural Networks for Group Shifts*, **ICLR**. (group structure as the object to be robust to)
- Arjovsky M, Bottou L, Gulrajani I, Lopez-Paz D 2019, *Invariant Risk Minimization*, arXiv:1907.02893. (selecting for evidence that holds across environments)
- Sugiyama M, Krauledat M, Müller K-R 2007, *Covariate Shift Adaptation by Importance Weighted Cross Validation*, **JMLR** 8:985–1005. (held-out-group estimation under shift)
- Abdelaal T, et al. 2019, *A comparison of automatic cell identification methods for single-cell RNA sequencing data*, **Genome Biology** 20:194. (cross-platform annotation is where methods degrade)
- Luecken MD, et al. 2022, *Benchmarking atlas-level data integration in single-cell genomics*, **Nature Methods** 19:41–50. (batch structure vs biological structure, and how easily the two are confused)
