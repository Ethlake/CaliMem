# Protein Variant-Effect Curation — Knowledge Reference

The model, its recipe, the split map, and the metrics are **frozen**. Your action space is
exactly one thing: **which training rows to keep**, matched on `variant_id`. There is no
feature mask in this domain and no `--features` flag. Rows may be dropped and reordered;
reordering is neutralised by the runner, so in practice the only lever is the drop.

What follows is background on what makes a training set of protein variants easy or hard to
learn from. It is knowledge, not a task list — and unusually for a knowledge base, **most of
it is a record of things that did not work.** The package measured every lever below on four
shipped cohorts under the frozen recipe; the deltas live on each card and the verdicts are
kept verbatim. Read them as measurements, not as prohibitions: a `null` verdict means the
effect was inside the measured noise band on those cohorts at that parameter, not that the
mechanism is inert everywhere.

## Before any lever: is this cell even movable?

**Compute rows-kept ÷ the fitted model's feature dimension, and record it in FACTS at iter1.** This
number decides whether the rest of this reference is worth reading on the cell you are on, and it is
the one thing here that has been checked against a proper null.

The package measured the mechanism without naming it: `cap_per_position` at k=10 cost `esm2_ridge`
−0.1582 on `blat_ecolx` and cost `aa_property_ridge` −0.0031 — the same cut, a fifty-fold difference
in harm. The explanation is capacity, not biology: the ridge on 480-dimensional embeddings needs rows
to estimate its coefficients; the 57-feature model does not.

Put this benchmark's numbers against that. At the exact 50% budget `blat_ecolx` keeps 1,447 rows, so
`esm2_ridge` fits 480 coefficients from 1,447 rows — about **3 rows per feature** — while
`aa_property_ridge` sits near **25**, and `tpmt_human` is tighter still at about 2.3. `esm2_mlp` is
more exposed again: more parameters, estimated by gradient descent rather than in closed form.

Measured consequence, against the correct null (draw 15 legal subsets at random, keep the best —
which is what a 15-iteration search is competing with):

| rows/feature | outcome |
|---|---|
| ≈ 3–7 | curation beats random search decisively (p < 1e-4) |
| ≥ 25 | **no curation beat random search**, on either scaffold, on any cohort tried |

The split was monotone with no exceptions. On a cell above ~20 rows per feature the honest move is to
say so in FACTS and spend the iterations somewhere the model is actually data-starved — not to work
down the lever list. A 25-rows-per-feature ridge does not care which half of the rows it gets, and
every structured deviation from a representative random half measured null-to-harmful there.

**How to use the number.** Below ~5 rows/feature the row count is already the binding constraint:
prefer levers that change *which* rows are kept at constant count (§P09, §P10, §P13) over levers that
also concentrate the retained set — capping, binning, per-group levelling all pay capacity twice.
Above ~20, aggressive selection is affordable but is unlikely to buy anything.

## What makes this training set hard

**The evaluation asks for extrapolation, not interpolation.** The splits are
residue-position-disjoint: every position the model is scored on is absent from training. So a
curation that improves the fit at seen positions buys nothing, and the only thing that can cross the
split is a general relationship between substitution chemistry and effect. This is why the position
floor (≥30 distinct positions) is the one that bites, and why coverage has to be measured in a space
the model can generalise over rather than by counting positions — canonical train already covers
every training position, so counting them cannot add anything.
*Deeper treatment:* `P04-cap-per-position` (why counting fails) · `P10-featurizer-space-coverage` ·
`P13-position-severity-joint-selection`

**The label is an assay reading, and the metric ranks all of it.** Spearman is computed over the
whole score range, so the bottom of the distribution is not noise to be cleaned away — it is part of
what the model is asked to order, and it anchors where the rest of the ranking sits. The published
intuition (remove the dead variants and the model learns the useful range) is real in a different
setting, directed-evolution optimum-finding, and the package measured it as harmful on all four
assays for both models, more harmful the more you delete. Run that argument forwards and it says
where the *redundant* rows are instead: in the dense interior, not the tails — but check first
whether the dense region and the bottom tail are the same thing on your assay, because on
`blat_ecolx` they are (936 of 2,894 training rows pile up within 0.1 of the minimum).
*Deeper treatment:* `P01-drop-dead-variants` · `P11-rank-anchor-retention`

**The strongest quality filter in the literature is not implementable, and its obvious proxy is worse
than nothing.** ProteinGym ships no read counts, replicates or standard errors, so measurement-error
filtering is out. Substituting within-position dispersion for it measured negative on seven of eight
cells, for a comprehensible reason: a variant far from its position's median is usually a real
effect. The model's own out-of-fold disagreement measures learnability instead of biology — but it
has to be computed on position-disjoint folds, or it measures interpolation the real eval never gets.
*Deeper treatment:* `P06-drop-position-outliers` (the failed proxy) · `P09-out-of-fold-disagreement`

Each named directory holds the full treatment of one lever: the rule, the mechanism with its primary
citations, and the conditions under which it applies.

## What the package already measured, and how far to trust it

The package swept eight single-column levers on four assays against two models and reports that not
one produces a reliable gain; three of those cards are kept here (`P01`, `P04`, `P06`) because an
agent will think of them and because their *mechanisms* are load-bearing elsewhere in this reference.

Two cautions about those numbers, both of which have now been checked:

- They were measured at **90% retention**. This benchmark runs at 50%. A more aggressive deletion has
  more variance, so the package's implied noise floor is too narrow here — re-measured at 50% in this
  suite, the equivalent bands came out roughly **2.5× wider**. A gap that clears the published band
  may not clear the real one.
- The package ships **no null band at all** for this domain, only a frozen seed. Measured here over 20
  random 50% draws: `blat_ecolx`/`aa_property_ridge` ±0.0324, `blat_ecolx`/`esm2_ridge` **±0.0893**,
  `cp2c9_human`/`esm2_ridge` ±0.0484 (2 sd). On the esm2 cells that band is larger than most gains
  anyone has reported. Put the number for your cell in FACTS before you interpret any delta.

`P09`–`P13` are **not** in the package's sweep. They sit in the region its closing paragraph names as
unexplored — model-conditioned rules, and rules conditioned on more than one column. Two of them have
since appeared in winning recipes in this suite: `P10`'s embedding-space coverage combined with
`P11`'s anchors on `blat_ecolx`/`esm2_ridge`, and `P13`'s severity spanning on
`cp2c9_human`/`esm2_ridge`. Neither result has been replicated, and both are on cells the capacity
gate above marks as movable.

## Levers that want opposite things

Applying two of these without noticing is how a run ends up with a subset that has no interpretable
property and a result it cannot attribute.

- *Span vs anchor.* `P10` thins dense regions to spread the retained rows through feature space;
  `P11` thins dense regions to preserve the score **range**. They cut in the same place for opposite
  reasons. One per iteration.
- *Severity spanning vs rank anchoring.* `P13` pushes each position toward its most extreme
  substitutions, which is where `P11`'s protected tails already live. Together they concentrate the
  retained set at both ends of the score distribution — a third thing neither card predicts.
- *Out-of-fold disagreement vs mislabel exclusion.* `P09` ranks rows by how poorly the rest of
  training predicts them. Spending a budget on that ranking is legitimate; calling those rows
  mismeasured is `P06`'s claim, with `P06`'s negative result attached.
- *Capacity vs everything.* The gate at the top is not a lever; it is the constraint the others run
  under. A null result on a capacity-limited cell may be capacity rather than mechanism. State the
  regime before the probe, not after the result.
- *Anything vs `seq_cnn`.* Its reseeding band is ±0.087 on `blat_ecolx`, larger than almost any
  curation effect here. A lever is not testable on it.

## Levers this package cannot offer

The package's own `agent_docs/curation_actions.md` closes with a list of curations that were
checked against the shipped data and found impossible here — measurement-error filtering,
structure-based selection, MSA-depth weighting. They are absent because the data does not carry
what they need, not because they are bad ideas. Do not reinvent them; read that section first.

## Invariants

- **Rows only.** Drop (and, pointlessly, reorder). No value edits, no added/renamed/reordered
  columns — including a column that merely annotates — no synthesis, augmentation, or
  oversampling, and never copy evaluation rows into training.
- **Labels are immutable.** `DMS_score` is compared at zero tolerance.
- **Dtypes and column order are part of the contract**; `variant_id` may not be a
  `CategoricalDtype`; the index must be unnamed (write with `index=False`).
- **Exact budget** (`target_rows`) *and* the package floors: ≥25% of canonical train, ≥30
  distinct positions, ≥10 distinct substituted amino acids, non-zero `DMS_score` variance.
- **The leakage guard**: `eval_positions_seen_in_train` must be 0.

## On noise

This package ships **no measured null band** — there is no `null_band_*.json`, only a frozen
seed. The per-card deltas are single measurements under that seed. So you do not get a
calibrated noise floor for free here: if a decision turns on a small gap, say in FACTS that the
floor is unmeasured rather than assuming a threshold.
