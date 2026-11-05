# Metrics - frozen embedding evaluation

The scorer evaluates only immutable validation or test rows of an integrated embedding. The neighbor graph is rebuilt
from those rows, so curation cannot improve a score merely by changing how many training cells appear in metric
neighborhoods. The integrator never receives `cell_type`; labels enter only `compute_metrics` inside the scorer.

This is an **embedding-compatible, scIB-style subset**, not a byte-for-byte reproduction of the original scIB
pipeline. In particular, LISI uses deterministic Euclidean embedding neighborhoods rather than graph shortest paths,
and ARI/NMI use a frozen KMeans procedure rather than Leiden resolution search. Do not compare these values directly
with published scIB tables. Every remaining deviation is listed under
[Deliberate deviations from scIB](#deliberate-deviations-from-scib).

`METRICS_VERSION` is exported from `metrics/__init__.py` and returned as `metrics_version` in every result. It is
**2.0.0**. Values produced by 1.x are not comparable with 2.x; see [Metric version history](#metric-version-history).

## Input contract

```python
compute_metrics(
    embedding,                 # N x D integrated evaluation rows
    batches,                   # N canonical evaluation batch labels
    labels,                    # N hidden canonical evaluation cell types
    embedding_before=...,      # row-aligned unintegrated evaluation PCA for PCR
    neighbor_k=15,
    lisi_k=90,
    silhouette_sample_size=5000,
    minimum_collapse_guard=0.20,
    seed=0,
    dataset=None,              # dataset alias, selects the frozen collapse-guard null
    guard_null=None,           # explicit null, overrides `dataset`
) -> dict
```

Inputs must have the same row count; `embedding` must contain at least three finite rows. All nearest-neighbor
searches use exact Euclidean kNN, exclude self, and reduce `k` to `N-1` for a small evaluation cohort.

`seed` governs only the silhouette subsample. The clustering seeds are **frozen inside the scorer**
(`CLUSTERING_SEEDS = (0, 1, 2, 3, 4)`) and are deliberately independent of the run seed, so reseeding a model cannot
move a published ARI or NMI.

### Determinism and row-order invariance

Two curations that differ only in row order must score identically, and the scorer enforces this at every step that
could otherwise depend on input position:

- **Clustering.** KMeans is fit on a canonically row-sorted copy of the embedding and the assignment is mapped back,
  because k-means++ draws its seeds by row position.
- **Silhouette subsampling.** Candidates are ranked by row content *and* the category being scored before the frozen
  RNG selects among them, because drawing from positions in input order would make every silhouette depend on cohort
  ordering. The category matters: the per-label allocation cannot always fill the cap, the leftover pool spans
  labels, and ranking on coordinates alone leaves bit-identical rows carrying *different* labels tied and therefore
  ordered by input position. On a 5,026-cell cohort whose rows are drawn from 25 prototypes that cost `label_asw`
  `1.7e-5` under a row permutation; keyed on `(coordinates, category)` the selected `(content, label)` multiset is
  identical and the delta is `1.1e-16`.
- **Nearest neighbors.** Distance ties are broken by a canonical order of the neighbor's embedding *content*, not by
  its row index (see [Degenerate neighborhoods](#degenerate-neighborhoods)).

This was verified during development with permutation tests on well-separated, collapsed, and
duplicate-heavy embeddings, and separately on a cohort larger than `silhouette_sample_size` so the subsample path is
actually reached - every other fixture is below the cap, where `_stratified_sample` short-circuits. On the shipped
validation cohorts the worst observed permutation delta is `2.3e-14` (real, quantized, rank-collapsed and all-zeros
variants of all three); on the untouched real embeddings it is `4e-17`.

## How commonly the field reports each metric

Every scored metric carries a **commonality rank**. It answers a question a reader of a
frozen benchmark is entitled to ask: is this a statistic everyone reports, or one that only
exists inside the scIB panel? The ranks live in `metrics.METRIC_COMMONALITY`, are tagged at
each implementation site in `integration_metrics.py`. `metrics.METRIC_COMMONALITY` is the
machine-readable source of truth; this table renders it.

| rank | meaning |
|---|---|
| **R1** | universal — reported in essentially every paper on the task, and standard well outside single-cell analysis |
| **R2** | field standard — reported by every major benchmark of this task |
| **R3** | panel standard — appears whenever the scIB panel is run, seldom on its own |
| **R4** | occasional — a minority of papers; routinely dropped even by scIB users |

| key | rank | panel | who established / reports it |
|---|:--:|:--:|---|
| `ari` | **R1** | bio | Hubert & Arabie 1985; reported by scIB, Tran 2020, Open Problems and nearly every integration method paper |
| `nmi` | **R1** | bio | Strehl & Ghosh 2002; reported alongside ARI by the same benchmarks |
| `label_asw` | **R2** | bio | silhouette on cell-type labels; scIB bio panel, Tran 2020, Buttner 2019 |
| `clisi` | **R2** | bio | Korsunsky et al. 2019 (Harmony); scIB biological-conservation panel |
| `isolated_label_f1` | **R4** | bio | scIB only; routinely dropped. Additionally the weakest member here -- it is undefined on pancreas (every label appears in the same number of batches, so the isolated set is empty) and correlates -0.45 with ARI across development runs |
| `isolated_label_asw` | **R4** | bio | scIB only; routinely dropped even by papers that run the scIB panel |
| `batch_asw` | **R2** | batch | scIB batch panel; the silhouette-based mixing statistic |
| `ilisi` | **R2** | batch | Korsunsky et al. 2019 (Harmony) introduced LISI; scIB batch panel |
| `graph_connectivity` | **R3** | batch | introduced by scIB; widely reported because the scIB panel is the standard, rarely computed on its own |
| `pcr_comparison` | **R3** | batch | scIB; descends from the PC-regression idea in Buttner et al. 2019 |

**kBET is the one R2-tier metric this package does not implement.** It is the only scIB
metric requiring R, which the no-R constraint rules out; see
[Metrics from the scIB panel this package does not implement](#metrics-from-the-scib-panel-this-package-does-not-implement).

### Why the panel was not trimmed to the R1/R2 core

The instinct on seeing four R3/R4 metrics is to cut them. Three measurements argue against it:

1. **These ten are exactly scIB's embedding-applicable subset.** Cutting to the common few
   would make this package *less* conformant with the benchmark its atlases, its 0.6/0.4
   weighting and its metric definitions come from — not more.
2. **They are measurably non-redundant.** Ranking models within each dataset across the
   development runs, the highest Spearman correlation between any two scored metrics is
   **0.76** (`nmi`/`clisi`); `batch_asw` vs `ari` is **−0.03**. Nothing here restates
   anything else.
3. **Every one feeds the headline.** `bio_score` and `batch_score` are means over these
   keys, so dropping one invalidates every frozen number, every noise band, and all three
   reference evidence files.

The genuinely weak member is `isolated_label_f1`: R4, undefined on pancreas, and correlated
**−0.45** with ARI. That is a coverage defect worth fixing rather than a commonality problem
worth cutting — it is reported as `null` and excluded from `metric_coverage` when undefined,
never silently imputed.

## Biological-conservation metrics

| key | exact benchmark definition | range/direction |
|---|---|---|
| `ari` | adjusted Rand index between hidden labels and the frozen KMeans clusters, averaged over the frozen scorer seeds; negative values clipped to 0 | `[0,1]`, higher |
| `nmi` | arithmetic normalized mutual information for the same clusters, averaged the same way | `[0,1]`, higher |
| `label_asw` | Euclidean cell-type silhouette, transformed as `(ASW + 1) / 2` | `[0,1]`, higher |
| `clisi` | median normalized inverse-Simpson cell-type purity over 90-NN neighborhoods | `[0,1]`, higher |
| `isolated_label_f1` | mean over isolated labels of the size-aware majority-neighborhood F1 (a kNN rule; scIB uses a clustering sweep — see Deliberate deviations) | `[0,1]`, higher |
| `isolated_label_asw` | mean over isolated labels of the binary isolated-vs-rest silhouette (the paper-era scIB form; current `scib` main differs) | `[0,1]`, higher |

### Clustering

The frozen clustering procedure uses the true number of evaluation cell types **inside the scorer only**. It runs
scikit-learn KMeans with `init="k-means++"`, `n_init=25`, and `max_iter=300`, once per frozen scorer seed, on the
canonically row-sorted embedding. ARI and NMI are the means across seeds; the per-seed values are reported as
`ari_per_seed` and `nmi_per_seed`. This label-derived cluster count and the labels themselves never enter an
integration method or curation.

`overall_score_per_seed` recomputes the whole headline aggregation once per clustering seed, and
`repeatability_band` is its `max - min`. **A curation gain smaller than the band is scorer noise, not a result.**
Frozen reference bands for the unintegrated `pca` baseline on the canonical validation splits are in
`configs/metrics.json`: pancreas `0.0267`, immune `0.0002`, lung `0.0045`.

Read the band as a **floor on scorer noise, not a bound on it**, and read the per-run value rather than the frozen
`pca` one. The band holds the embedding fixed and varies only the clustering seed, so it cannot see the run-to-run
movement of the embedding itself. Measured: four RNG-only 40% subsets of the immune training set - scientifically
identical curations - fitted with `harmony` under the scored inductive contract move `overall_score` by `0.0117`,
while their per-run bands are `0.0023`-`0.0107` and the frozen `pca` band for immune is `0.0002`. The same four
subsets moved the v1 farthest-point headline by `0.0265`, so the seed average roughly halves the spread rather than
removing it. Treat a gain below `max(repeatability_band, a re-run of the same curation under a different subset
seed)` as noise.

### Silhouettes

Silhouette calculations use a deterministic, content-ranked, label-stratified sample of at most 5,000 cells. If the
cohort is smaller, all cells are used.

### cLISI

For cLISI, let `L_i = 1 / sum_c p_ic^2`, where `p_ic` is the fraction of cell `i`'s 90 nearest neighbors with cell
type `c`. With `C` observed cell types:

```text
cLISI_i = (C - L_i) / (C - 1)
clisi   = median(cLISI_i)
```

Thus a locally pure biological neighborhood scores 1. This deterministic inverse-Simpson calculation omits the
entropy/perplexity weighting and graph shortest-path neighborhoods of original scIB LISI. With fewer than two
observed cell types cLISI is `NaN`, not 1: a single-label cohort carries no purity information and must not be able
to claim a perfect score.

### Isolated labels

An isolated label is any label represented in the minimum number of evaluation batches; following scIB, if *every*
label is isolated the set is empty and the isolated metrics are undefined rather than silently treated as perfect.

`isolated_label_f1` predicts the label where at least half of a cell's `k_eff` neighbors carry it, with

```text
k_eff = min(neighbor_k, count - 1)
```

The size-aware `k_eff` matters. At a fixed `neighbor_k = 15`, a label with `n` cells can never exceed recall
`(n-1)/15`, so pancreas `epsilon` (n=4) and lung `Ionocytes` (n=7) were **arithmetically pinned to 0.0 for every
possible embedding, including a perfect one**, while still counting for one sixth of `bio_score`. With `k_eff`, an
embedding that co-locates the label reaches F1 `1.0`; this was verified on synthetic fixtures and on real pancreas.

A label with fewer than two cells is still structurally unscoreable and returns `NaN`, so it drops out of
`bio_score` and is recorded by `metric_coverage`. Per-label values are always published as
`isolated_label_f1_per_label` and `isolated_label_asw_per_label`, so one degenerate label cannot silently pin the
mean.

`isolated_label_asw` is the scIB binary silhouette: the isolated label against everything else as a two-group
partition, transformed as `(ASW + 1) / 2`.

## Batch-removal metrics

| key | exact benchmark definition | range/direction |
|---|---|---|
| `batch_asw` | mean across eligible cell types of the per-cell `mean(1 - abs(s_i))` batch silhouette | `[0,1]`, higher |
| `ilisi` | median normalized inverse-Simpson batch diversity over 90-NN neighborhoods | `[0,1]`, higher |
| `graph_connectivity` | mean by cell type of largest same-type connected-component fraction in the symmetrized 15-NN graph | `[0,1]`, higher |
| `pcr_comparison` | relative reduction in batch-explained principal-component variance versus the row-aligned unintegrated embedding | `[0,1]`, higher |

`graph_connectivity` skips cell types left with one cell or fewer after ambiguous cells are removed, rather than
crediting them a free `1.0`: a singleton is trivially connected and would only inflate the macro-average.

Batch ASW is computed within each cell type and macro-averaged, so biological separation is not mistaken for poor
batch mixing. Types with fewer than two represented batches or an undefined silhouette are skipped and reflected in
metric diagnostics. The per-cell aggregation is the scIB form: folding the mean inside the absolute value
(`1 - abs(mean(s_i))`) lets positive and negative silhouettes cancel and is a strict upper bound by Jensen's
inequality. Measured optimistic bias of the old form on the shipped validation cohorts: pancreas `+0.054`,
immune `+0.061`, lung `+0.074`.

For iLISI, with `B` observed batches and inverse-Simpson value `L_i`:

```text
iLISI_i = (L_i - 1) / (B - 1)
ilisi   = median(iLISI_i)
```

With fewer than two observed batches iLISI is `NaN`, for the same reason cLISI is.

For PCR, the scorer one-hot encodes batch, regresses embedding dimensions on it, weights per-dimension R-squared by
variance, and computes:

```text
pcr_comparison = clip((PCR_before - PCR_after) / PCR_before, 0, 1)
```

When `PCR_before` is effectively zero, the result is 1 only if `PCR_after` is also effectively zero. The runner
computes `embedding_before` from the FROZEN canonical training reference and the canonical `highly_variable`
panel -- not from the curated cells or the curated mask -- so the denominator of `(before - after)/before` cannot be
moved by curation. It uses the same evaluation rows and representation as
that run, then takes its row-aligned evaluation suffix. Consequently PCR is a valid within-run before/after
comparison, but its `before` reference can change when curation changes the training rows or feature mask. Passing
the integrated embedding itself would make the comparison uninformative.

## Degenerate neighborhoods

Nearest-neighbor ties used to be broken by row index. Because the shipped validation splits are locally grouped
(immune val is batch-blocked), an **all-zeros embedding** could exploit that ordering and report `clisi = 0.989` on
lung against an honest `0.587`.

The scorer now groups identical embedding rows, orders candidates by `(distance, canonical order of row content)`,
and flags a cell **ambiguous** when its k-th neighbor falls inside a group of identical rows that is only partly
included: the neighborhood then depends on input row order alone and nothing else can rescue it.

- Ambiguous cells are excluded from `clisi`, `ilisi`, `graph_connectivity`, and `isolated_label_f1`.
- If more than `maximum_ambiguous_neighbor_fraction` (0.50) of cells are ambiguous, those metrics are `NaN`.
- `ambiguous_neighbor_fraction` is always reported, as the worst of the `neighbor_k` and `lisi_k` graphs.

An all-zeros embedding therefore has `ambiguous_neighbor_fraction = 1.0`, four `NaN` metrics,
`metric_coverage = 0.60`, `bio_score = 0.25`, and a failed guard.

## Aggregation and safeguards

```text
bio_score = mean(
    ari, nmi, label_asw, clisi,
    isolated_label_f1, isolated_label_asw
)

batch_score = mean(
    batch_asw, ilisi, graph_connectivity, pcr_comparison
)

overall_score = 0.60 * bio_score + 0.40 * batch_score
```

The 60/40 weighting follows [scIB](https://doi.org/10.1038/s41592-021-01336-8). Component means use finite metrics
and the scorer reports the finite fraction as `metric_coverage`. A result with incomplete coverage must disclose it;
it must not silently appear directly comparable to a complete run. The runner separately reports `row_coverage`, the
fraction of immutable evaluation IDs present in the scored embedding; valid runs require `row_coverage == 1.0`.

### Collapse guard (null-calibrated)

Total embedding variance at or below `1e-12` is geometric collapse and forces `collapse_guard_raw = 0`. Otherwise:

```text
collapse_guard_raw = mean(ari, nmi, label_asw, clisi)
collapse_guard     = clip((collapse_guard_raw - null) / (1 - null), 0, 1)
```

The raw quantity is **not** zero at chance. A pure N(0,1) random embedding scores `collapse_guard_raw` around
`0.26`-`0.30` on the shipped cohorts, because `label_asw` floors near `0.49` and `clisi` floors at `0.55`-`0.71`
from cell-type frequency skew alone - so the uncalibrated guard let a pure random embedding pass a `0.20` floor on
all three datasets. The null is therefore measured per dataset and frozen in `configs/metrics.json`
(pancreas `0.3034`, immune `0.2987`, lung `0.2594`, default `0.2987`), with the recipe recorded alongside it, and
`collapse_guard` is rescaled so **0 means indistinguishable from chance and 0.20 means 20% of the way from chance to
perfect**. The reported `collapse_guard_null` and `collapse_guard_null_source` say which null was applied; pass
`dataset=` for the frozen per-dataset value or `guard_null=` to override.

Nulls depend on the evaluation cohort's batch and cell-type composition, so they are computed from the canonical
evaluation rows of each dataset and must be re-measured if a split changes.

`collapse_guard_pass` requires `collapse_guard >= minimum_collapse_guard` (0.20, the frozen engineering floor in
`configs/metrics.json`). This floor is a benchmark safeguard, not a threshold published by scIB.

### Batch-partition guard (orthogonal)

The collapse guard is built from four of the six `BIO_KEYS`, so it can never flag anything `bio_score` does not
already show. `batch_partition_ari` is a genuinely orthogonal check: the **same** frozen clustering is refit with
`k` equal to the batch count and scored against `batch` instead of `cell_type`. A high value means the embedding is
still organized by batch. Its random-embedding null is `0.0002`, so the frozen ceiling of `0.20` carries the same
meaning as the collapse-guard floor - at most 20% of the way from chance to a fully batch-partitioned embedding.

```text
batch_structure_pass = batch_partition_ari <= 0.20
guards_pass          = collapse_guard_pass and batch_structure_pass
```

The unintegrated `pca` control is expected to fail `batch_structure_pass` on batch-dominated datasets; on the
canonical validation splits it scores `0.094` (pancreas), `0.168` (immune), and `0.231` (lung, failing). That is the
correct signal, not a bug: an uncorrected embedding *is* organized by batch.


**Measured proof that this guard has teeth.** Across the full uncurated reference grid (5 models × 3
datasets, CPU), `batch_partition_ari` is:

| | `pca` *(control)* | `combat` | `harmony` | `cvae` | `mmd` |
|---|---:|---:|---:|---:|---:|
| `pancreas` | 0.0938 | 0.0274 | 0.0193 | 0.0282 | 0.0176 |
| `lung` | **0.2306** ✗ | 0.1280 | 0.0927 | 0.1209 | 0.1917 |
| `immune` | 0.1680 | 0.0810 | 0.0011 | 0.0134 | 0.0011 |

The **unintegrated control fails the guard on lung** (0.2306 against the 0.20 ceiling) and every real
corrector passes. That is the guard behaving exactly as designed: lung has 16 batches with a large
technology effect, so an embedding with no batch correction genuinely *is* still organized by batch, and
the guard says so. A guard that never fires on the negative control would be evidence the ceiling was set
too loosely.

Note also `mmd` on lung at 0.1917 — inside the ceiling but the closest of any corrector. `mmd` learns its
correction from the reference's composition rather than getting it from the architecture, so it is the
model most likely to trip this guard under an aggressive curation. Check it there first.

### Effective rank

`effective_rank` is the entropy effective rank of centered singular-value energy, normalized by the maximum possible
rank. It is 0 for a constant embedding and approaches 1 when variance is broadly distributed across available
dimensions. It is diagnostic, not part of the headline.

## Interpretation rules

- Never report `overall_score` without `bio_score`, `batch_score`, `collapse_guard`, `batch_partition_ari`, both
  coverage values, `repeatability_band`, and the component metrics.
- **A run with `guards_pass == False` or `metric_coverage < 1.0` is not a comparable result.** `overall_score` is a
  weighted mean of the metrics that are defined; a degenerate embedding that pushes half of them to `NaN` can still
  print a mid-range number, and only the guards and coverage reveal it.
- Treat any difference smaller than `repeatability_band` as scorer noise.
- Reject an apparent gain driven by a meaningful biological-score or isolated-label collapse. Read
  `isolated_label_f1_per_label`, not only the mean.
- Treat high biology plus low batch score as likely undercorrection; high batch plus low biology as overcorrection.
- Compare only identical dataset, evaluation split, method backend, feature mask, layer, seed, and
  `metrics_version`.
- Do not use an integrated embedding for differential expression, abundance testing, or causal inference.

### The null-curation noise band — how big a change has to be before it means anything

`repeatability_band` (published per dataset) captures **scorer** noise: the spread of
`overall_score` across the frozen clustering seeds for one fixed embedding. It is a floor,
but it is not the right floor for judging a curation, because it does not include the
model's own sensitivity to *which cells it happened to receive*.

`configs/metrics.json` therefore also publishes a **null-curation band** per
(dataset, model): `2 * sd` of `overall_score` across **eight** *scientifically identical*
curations — random stratified 50%-retention subsets of canonical train, differing only by
RNG seed.

| dataset | `pca` | `combat` | `harmony` | `cvae` | `mmd` |
|---|---|---|---|---|---|
| `pancreas` | 0.0073 | **0.0048** | 0.0159 | 0.0101 | 0.0086 |
| `lung` | 0.0017 | 0.0075 | 0.0063 | 0.0082 | **0.0053** |
| `immune` | 0.0022 | **0.0035** | 0.0061 | 0.0062 | 0.0267 |

**A curation delta smaller than its band is sampling noise, not a result.** Three things
follow that are not obvious from the leaderboard:

- **`combat` is the most sensitive instrument in the set** on two of three atlases
  (0.0035–0.0075). If you want to detect a small but real composition effect, measure it
  there first.
- **`mmd` is tight on pancreas and lung (0.0053–0.0086) but loose on immune (0.0267)** —
  five times its own lung band. A 0.02 gain measured only on `mmd`/immune is
  indistinguishable from reshuffling which cells you kept. This is the one place in the
  package where the instrument choice matters more than the dataset choice.
- **`pca`, the control, is the tightest everywhere** (0.0017–0.0073), as it must be: it does
  no correction, so it has no correction to be unstable about.

**The estimator changed, and the reason is instructive.** v1 of this table reported
`max − min` over **four** seeds. The range of a 4-sample set is a high-variance estimator
that also grows with sample count, and an independent re-measurement of the same quantity
moved individual bands by 2× in *both* directions — a number that unstable cannot be the
threshold an agent uses to decide whether a result is real. The current table is `2 * sd`
over eight seeds (a consistent estimator, ≈95% interval for a roughly normal spread), and
`configs/metrics.json` retains the observed range alongside it so the estimate can be
audited rather than trusted.

Regenerate with the recipe in `configs/metrics.json:null_curation_band.recipe`.

## Deliberate deviations from scIB

Reference points, because "scIB" names two different things and they do not agree with each other:

- **the paper** — Luecken et al., *Nature Methods* 19:41-50 (2022);
- **the `scib` package** — <https://github.com/theislab/scib>, MIT, whose current `main` has moved on from the
  paper in several metrics;
- **`scib-metrics`** — <https://github.com/YosefLab/scib-metrics>, BSD-3-Clause, a maintained pure-Python
  reimplementation. Where it differs from `scib`, it is noted below, because it independently made two of the
  same choices this package did.

| area | scIB | here | why |
|---|---|---|---|
| clustering | **paper**: Louvain swept 0.1–2.0 in steps of 0.1, keeping the partition with highest NMI. **package**: Leiden over 10 resolutions 0.2–2.0 | KMeans `k-means++`, `n_init=25`, `k` = true label count, averaged over 5 frozen seeds | `leidenalg` is not in the core scientific stack this package promises. Note `scib-metrics` makes the **same** substitution — its default `nmi_ari_cluster_labels_kmeans` uses KMeans with `k` = label count, documented there as an intentional deviation for efficiency. The seed average plus `repeatability_band` makes our version's cost measurable |
| LISI | graph shortest-path neighborhoods with perplexity-weighted (Gaussian-kernel) Simpson index; `scib` shells out to a compiled C++ binary to build them | exact Euclidean kNN inverse-Simpson, unweighted | portability and determinism — the upstream path is not installable from the core stack. `scib-metrics` also uses exact kNN (`ilisi_knn`/`clisi_knn`), and its rescaling formulas are identical to ours. **The one genuine remaining gap is the perplexity/Gaussian weighting inside the Simpson index**, which we do not implement |
| LISI, single category | `1.0` | `NaN` | a single-batch or single-label cohort carries no information; returning 1.0 let a 3-cell cohort report `overall_score = 1.0` |
| isolated-label F1 | a **clustering sweep that maximizes F1 for the isolated label**, taking the best-matching cluster (`scib/metrics/isolated_labels.py`) — *not* a fixed-`k` neighborhood rule | `k_eff = min(neighbor_k, count - 1)` majority-neighborhood F1 | this is a **larger deviation than a threshold tweak**: ours is a kNN rule, scIB's is an optimized clustering. Ours is chosen for the same reason as the clustering row. The `k_eff` correction is still necessary for *our* rule — at fixed `k` a label with `n` cells caps at `(n-1)/k` and pancreas `epsilon` (n=4) was a constant 0 for every possible embedding — but it fixes our metric, not a scIB defect |
| isolated-label ASW | **`scib` v1.0.0/v1.1.0 (paper era)**: binary isolated-vs-rest silhouette. **current `scib` main and `scib-metrics`**: `silhouette_samples` over the full multi-label partition, averaged over the isolated label's cells | binary isolated-vs-rest silhouette | matches the paper-era definition. Pinned here because the two upstream versions disagree and the choice is not obvious |
| metric scaling | each metric **min-max scaled within a task across the methods being compared**, then weighted 0.6/0.4 | raw `[0,1]` metrics, weighted 0.6/0.4 | **structurally impossible here.** scIB scales against a cohort of competing methods; a curation benchmark scores one run at a time. This is the deepest reason our numbers cannot be compared with published scIB tables, over and above version and environment differences |
| collapse guard | not in scIB | null-calibrated, plus an orthogonal batch-partition ARI | benchmark safeguard; the raw form passed a pure random embedding |
| neighbor ties | sklearn index order | canonical row-content order, with `NaN` for irreducibly ambiguous cohorts | index-order ties let an all-zeros embedding score `clisi = 0.989` |
| graph connectivity, singleton label | contributes `1.0` | skipped | a one-cell type is trivially connected and only inflates the macro-average |

`batch_asw` is **not** a deviation: our per-cell `mean(1 - |s_i|)` within label, macro-averaged across labels,
is the form in `scib`'s own docstring and in `scib-metrics`.

### Metrics from the scIB panel this package does not implement

scIB defines 14 metrics; we implement 10. The four missing ones, and why:

| metric | status here |
|---|---|
| **kBET** | not implemented. It is the **only** scIB metric that requires R (`rpy2` + the kBET R package), which the no-R constraint rules out. A native chi-squared reimplementation is possible future work |
| **HVG overlap** | **not applicable.** It is defined on a corrected *feature matrix*, and every model here returns an *embedding*. It is undefined for this package's output contract, not merely unimplemented |
| **cell-cycle conservation** | applicable — scIB computes it on embeddings — and implementable from a cell-cycle gene set with PC regression. Not implemented; a reasonable addition |
| **trajectory conservation** | applicable in principle (Spearman correlation of diffusion pseudotime before vs after). Needs care under this package's **inductive** contract, where the scored object contains only query cells |

## Metric version history

- **2.0.0** - clustering initialization, isolated-label F1 reachability, `batch_asw` aggregation,
  `isolated_label_asw` binarization, guard null calibration plus the batch-partition guard, content-derived neighbor
  tie-breaks, and single-category LISI all changed. Every published number moves; 1.x results are not comparable.
- **1.0.0** - initial release.

## Relationship to primary implementations

Original scIB formulas and design are available in:

- [scIB paper](https://doi.org/10.1038/s41592-021-01336-8)
- [LISI implementation](https://github.com/theislab/scib/blob/main/scib/metrics/lisi.py)
- [Silhouette implementation](https://github.com/theislab/scib/blob/main/scib/metrics/silhouette.py)
- [Isolated-label implementation](https://github.com/theislab/scib/blob/main/scib/metrics/isolated_labels.py)
- [Graph-connectivity implementation](https://github.com/theislab/scib/blob/main/scib/metrics/graph_connectivity.py)
- [PCR implementation](https://github.com/theislab/scib/blob/main/scib/metrics/pcr.py)

The deviations above are deliberate portability and correctness choices and must remain visible in result reports.
