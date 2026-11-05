# Single-Cell Cell-Type Annotation — Curation Knowledge Reference

The classifier, its training recipe, the fixed split, the rejection threshold, and the metrics
are **frozen**. Your action space is exactly two things: **which canonical training cells to
keep** (matched on `obs['source_index']`), and **one boolean `var['curation_selected']` gene
mask**. That is all of it.

What follows is background on what goes wrong in data of this kind and why it damages a
classifier fitted on it. It is knowledge, not a task list — nothing here is a move you are
expected to make, and the move that wins is often one none of it names. Every claim below is a
prior about single-cell data in general, not a measurement of the file in front of you: check
it against your own data before acting on it.

## What goes wrong in this kind of data

**The label may not be what you think it is.** A cell-type label is an annotation someone
produced, at a granularity they chose, from a marker panel or a clustering they trusted. Two
labels can name overlapping populations; one label can cover a continuum the classifier is
asked to cut; and an individual cell can carry a label its expression does not support, which
plants a point of one class inside another's region. When the evaluation set holds populations
that were never in training, the model must refuse rather than force the nearest known class —
and it refuses on a confidence score whose calibration is a property of the training
composition you control.
*Deeper treatment:* `A1-label-space-audit` · `A2-suspected-mislabel-exclusion` ·
`A3-open-set-target-definition` · `A4-calibration-aware-curation`

**The composition of the training set is the world the model sees.** Which studies, protocols,
donors and batches are represented — and in what proportion — determines what the fitted
boundary treats as signal. When one class comes mostly from one source, "class" and "source"
become partially the same variable and the model learns the wrong one. Frequency matters too,
but not simply: a class present in the thousands can crowd a class present in tens, while
cutting the abundant class also removes the boundary diversity that made it separable. A class
that falls below a handful of cells stops being learnable at all, and with a per-class-averaged
metric each collapsed class costs a full share of the score.
*Deeper treatment:* `B5-source-study-composition` · `B6-protocol-platform-composition` ·
`B7-class-balance-capping` · `B8-minimum-support-floors`

**The gene axis is real but, on data shaped like this, close to shut.** The reasoning that
makes it look open is sound: a gene detected in almost no cells contributes noise and a free
parameter; a gene detected only in one batch or one chemistry encodes the batch rather than the
biology; and the genes that separate two adjacent cell types can be low-variance and missing
from a variance-ranked panel. All true — and yet the canonical train-only HVG panel behaves as a
strong local optimum in practice. Narrowing it (by prevalence, by cross-batch support, by
supervised ranking) and widening it (to the full axis, or by adding named markers) have both
been tried extensively and both usually lose, with the occasional win small and not reproducible.
Treat the panel as settled unless you have a specific, measured reason to believe the gene axis
itself is inconsistent across your domains — and if you do reopen it, expect to spend a real
iteration and get a small answer.

**The measurement itself introduces structure that is not biology.** A droplet can capture only
the background RNA leaked by lysed cells — its vector is close to the sample average while
carrying one class's label. A single barcode can capture two cells, and the additive mixture
lands exactly on the decision boundary. Free-floating mRNA from lysed cells enters every
droplet, so the most abundant transcripts in the tissue (hormones, digestive enzymes) appear
across unrelated classes and blur the markers that define them. And sequencing depth decides
which transcripts cross the detection threshold at all, so two domains at different depths
differ in their sparsity pattern itself — a protocol signature that per-cell normalization
cannot remove, because it cannot restore a gene that was never detected.
*Deeper treatment:* `D13-low-information-exclusion` · `D14-doublet-exclusion` ·
`D15-ambient-marker-bleedthrough` · `D16-depth-harmonization`

**Some cells are simply worth more to this classifier than others, and that is not a
biological property.** A cell sitting on the boundary between two classes constrains the fitted
boundary sharply and is also the likeliest to be mislabelled or intermediate; a cell deep in its
class's interior pins down where the class *is* and constrains the boundary hardly at all — which
of the two a fixed budget should buy depends on how the boundary is estimated, not on the cell's
biology. A cell that a model fitted on the *rest* of the training set still predicts correctly is
carrying evidence its own neighbours agree with; a cell that a model fitted on *other batches or
protocols* still predicts correctly is carrying evidence that has already survived a domain
change, which is the same kind of crossing the evaluation will demand. And a random half of a
class keeps the class's shape, including the fact that its rare sub-states are rare — so a deep
cut can delete a mode entirely unless the selection is asked to cover the class rather than
sample it. All of these judgements are made with the model itself — cross-validated posteriors,
margins, distances to class centres, stability across held-out groups — and every one of them
depends as much on the space and estimator it is computed in as on the idea behind it.
*Deeper treatment:* `E17-decision-margin-selection` · `E18-out-of-fold-self-consistency` ·
`E19-group-invariant-selection` · `E20-coverage-diversity-coreset` ·
`E21-scoring-geometry-and-stability`

**Two of these mechanisms often want opposite things.** Applying both without noticing is how
a run ends up with a subset that has no interpretable property and a result it cannot attribute.
The tensions worth knowing before you stack anything:

- *Concentrate vs spread.* Margin-core selection and out-of-fold confidence ranking both spend
  the budget where a class is well modelled; coverage selection deliberately spends it where the
  class is sparse. One undoes the other, and a subset built from both is close to random.
- *Ambient score vs depth.* An ambient-contamination score computed on absolute expression rises
  with library size, so trimming on it preferentially removes deep cells — which is exactly what
  depth harmonization is trying to keep. Stratify the trim within depth bands, or the two levers
  cancel.
- *Doublet removal vs depth.* Doublet proxies flag the high end of the depth distribution. When
  the query domain is deeper than training, those are the most query-like cells you have.
- *Low-information exclusion vs depth.* Both act on the same two `obs` columns from opposite
  ends; a global threshold on either is a technology filter, and the two together can leave a
  narrow depth band that resembles neither domain.
- *Group-invariant selection vs source composition.* Selecting for cells that survive a held-out
  group can quietly reduce to "keep the majority group", which is a composition change wearing a
  scoring story.
- *Out-of-fold confidence vs mislabel exclusion.* Both rank cells by how poorly their own class
  predicts them. Excluding on a mislabel claim is a much stronger assertion than spending a budget
  on a ranking, and it carries the label invariants; do not slide from one into the other.
- *Feature-set size vs feature criterion.* How many genes and which genes are separate questions;
  changing both at once makes the result unattributable.
- *Scoring geometry is a dependency, not a rival.* Any margin, prototype, coverage or invariance
  score is only defined once the space, metric and estimator are fixed — change one of those and
  the same "mechanism" keeps a different set of cells.
- *Curves and confusion structure inform allocation; they do not replace it.* A per-class learning
  curve says where more cells still help; a confusion matrix says which pair carries the loss. A
  class that is saturated and uncontested should not receive budget however large or small it is.

Each named directory holds the full treatment of one mechanism: the biology, why it damages the
fitted model, a procedure sketch, validation checks, failure modes, an honest statement of how
strong the evidence is, and citations. Open one when you have a hypothesis it speaks to.

An earlier revision also shipped three filters (mitochondrial fraction, ribosomal fraction,
technical-program genes) and retired them: ribosomal fraction is class-correlated, so a
threshold on it filters classes rather than quality, and the others had no annotation-specific
support as filters. The quantities are still in `obs` and still describe something real.

## Invariants

- **Labels are immutable.** You may **exclude** a cell you believe is mislabelled, but you may
  **never** relabel one, merge two scored classes, split a class, or proxy-relabel (dropping
  every cell of class X that a marker rule calls class Y is relabeling with extra steps —
  forbidden).
- `X`, `layers`, every `obs` column, the rest of `var`, gene order, and `uns` are immutable and
  checked byte-for-byte. Oversampling is structurally impossible (a duplicate `source_index` is
  rejected).
- Never touch val/test. The rejection threshold is frozen — do not tune it.
- The mask must select **≥1** gene (no upper bound); a label-derived quantity must never enter
  it. Support floor: **≥3** cells per cell type.

## The three benchmark datasets

The harmonized `obs` exposes `cell_type` (training label), `evaluation_label` (scoring label,
`unknown` for held-out open-set populations), `source_index` (immutable row identity), and
provenance axes (`study`, `protocol`, `batch`, `donor`). `var['highly_variable']` is the
canonical train-only top-2000 HVG panel; `var['ncounts']`, `var['ncells']`, `var['n_sources']`
are train-derived gene stats. You see the **train** cells only; val/test are hidden.

- **pancreas_crosstech** — 16,350 cells, **12 scored classes**, `group_key = batch`; a
  **cross-technology** transfer. Authoritative layer is `source_expression` (not integer counts;
  `raw_integer_counts=False`); no mitochondrial genes.
- **pbmc_crossprotocol** — 16,977 cells, **5 classes**, `group_key = protocol`; a
  **cross-protocol** transfer, ~2,191 shared genes (label-free header intersection). Gene
  symbols follow R `make.names` (e.g. `MT.CO1`).
- **pbmc_open_set** — 7,331 cells, **7 known classes + a held-out `unknown` population** in
  test, `group_key = study`; the model must **reject** unknowns (frozen threshold 0.70).
  Headline is `known_macro_f1` on val, `open_macro_f1` on test; the coverage guard is
  `known_call_rate ≥ 0.50`. The `unknown` rows are test-only (built by the harness); no
  training row is `unknown`.

Every structural number above is schema. Anything else about these files — which mechanism is
live, what a threshold should be, what a lever is worth here — is yours to measure.

## Biology & cell-typing glossary

Every biological/biotechnological term (transcript, UMI, dropout, marker gene, lineage, FACS,
ambient RNA, mitochondrial fraction, Cell Ontology, macro-F1, calibration/ECE, open-set
rejection, …) is defined in the task's `agent_docs/prior_knowledge.md` **"Biology &
cell-typing glossary"** — read there for any term used here.

## Consolidated sources

Each directory's **Evidence / sources** carries its own citations; the full consolidated
bibliography is in `agent_docs/prior_knowledge.md`, **"Primary knowledge sources
(consolidated)"**.
