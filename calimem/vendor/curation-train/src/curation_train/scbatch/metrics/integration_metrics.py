"""Embedding-compatible scIB-style metrics with explicit collapse safeguards.

COMMONALITY RANK
----------------
Every scored metric carries a rank recording how widely the FIELD reports it, so that a
reader can tell a universal statistic from one that exists only inside the scIB panel. The
ranks are also machine-readable in `METRIC_COMMONALITY` below, and `metrics/README.md`
renders them. `METRIC_COMMONALITY` is the machine-readable source of truth: it and the scored panel
were verified to agree during development, and any new metric must be added to both.

    R1  universal -- reported in essentially every paper on the task, and standard well
        outside single-cell analysis.
    R2  field standard -- reported by every major benchmark of this task.
    R3  panel standard -- appears whenever the scIB panel is run, seldom on its own.
    R4  occasional -- a minority of papers; routinely dropped even by scIB users.

The panel was NOT trimmed to the R1/R2 core, and the reason is worth stating because it runs
against the usual instinct. These ten are exactly scIB's embedding-applicable subset, so
cutting to the most common few would make this package *less* conformant with the benchmark
its atlases and its 0.6/0.4 weighting come from, not more. They are also measurably
non-redundant: ranking the eight models that were benchmarked during development within each
dataset, the highest Spearman correlation between any two scored metrics is 0.76
(`nmi`/`clisi`) and `batch_asw` vs `ari` is -0.03. And each one feeds `bio_score`/`batch_score`,
so removing any would invalidate every frozen number, every noise band, and all three
reference evidence files.

Sources for the ranks: Luecken et al., *Nat Methods* 19:41-50 (2022) -- scIB, the 14-metric
panel and the 60/40 weighting; Korsunsky et al., *Nat Methods* 16:1289-1296 (2019) -- LISI;
Buttner et al., *Nat Methods* 16:43-49 (2019) -- kBET and PC regression; Tran et al., *Genome
Biology* 21:12 (2020) -- the 14-method batch-correction benchmark; Luecken et al., *Nat
Biotechnology* (2025), doi:10.1038/s41587-025-02694-w -- Open Problems, which reuses the scIB
metrics.

kBET is the one R2-tier metric this package does NOT implement. It is the only scIB metric
requiring R (`rpy2` plus the kBET package), which the no-R constraint rules out; see
`metrics/README.md`.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import OneHotEncoder

from .neighbors import inverse_simpson, neighbor_graph

METRICS_VERSION = "2.0.0"

BIO_KEYS = (
    "ari",
    "nmi",
    "label_asw",
    "clisi",
    "isolated_label_f1",
    "isolated_label_asw",
)
BATCH_KEYS = ("batch_asw", "ilisi", "graph_connectivity", "pcr_comparison")

#: (rank, who established or reports it) per scored metric. See the module docstring for
#: what the ranks mean and why the panel was not trimmed to the R1/R2 core.
METRIC_COMMONALITY: dict[str, tuple[str, str]] = {
    "ari": (
        "R1",
        "Hubert & Arabie 1985; reported by scIB, Tran 2020, Open Problems and nearly "
        "every integration method paper",
    ),
    "nmi": (
        "R1",
        "Strehl & Ghosh 2002; reported alongside ARI by the same benchmarks",
    ),
    "ilisi": (
        "R2",
        "Korsunsky et al. 2019 (Harmony) introduced LISI; scIB batch panel",
    ),
    "clisi": (
        "R2",
        "Korsunsky et al. 2019 (Harmony); scIB biological-conservation panel",
    ),
    "label_asw": (
        "R2",
        "silhouette on cell-type labels; scIB bio panel, Tran 2020, Buttner 2019",
    ),
    "batch_asw": (
        "R2",
        "scIB batch panel; the silhouette-based mixing statistic",
    ),
    "graph_connectivity": (
        "R3",
        "introduced by scIB; widely reported because the scIB panel is the standard, "
        "rarely computed on its own",
    ),
    "pcr_comparison": (
        "R3",
        "scIB; descends from the PC-regression idea in Buttner et al. 2019",
    ),
    "isolated_label_asw": (
        "R4",
        "scIB only; routinely dropped even by papers that run the scIB panel",
    ),
    "isolated_label_f1": (
        "R4",
        "scIB only; routinely dropped. Additionally the weakest member here -- it is "
        "undefined on pancreas (every label appears in the same number of batches, so "
        "the isolated set is empty) and correlates -0.45 with ARI across development runs",
    ),
}

# Clustering seeds are frozen inside the scorer and deliberately independent of the run
# seed, so a model reseed cannot move a published ARI/NMI.
CLUSTERING_SEEDS = (0, 1, 2, 3, 4)
CLUSTERING_N_INIT = 25

# Mean collapse-guard components of five N(0,1) random embeddings scored on the canonical
# validation cohort of each dataset, measured with this metric version. A guard of 0 means
# "indistinguishable from chance"; see metrics/README.md for the measurement recipe.
GUARD_NULL_REFERENCE = {
    "pancreas": 0.3034,
    "immune": 0.2987,
    "lung": 0.2594,
}
# Applied when the caller does not name a dataset; the median of the frozen references.
DEFAULT_GUARD_NULL = 0.2987
# Above this batch-partition ARI the embedding is still organized by batch.
BATCH_PARTITION_ARI_CEILING = 0.20
# Fraction of cells whose neighborhood may be row-order dependent before the
# neighbor-based metrics are reported as undefined.
MAXIMUM_AMBIGUOUS_FRACTION = 0.50
# Below this fraction of defined component metrics there is no headline. The metrics that
# survive a degenerate embedding are exactly the ones that saturate on it, so averaging
# over "whatever was still computable" rewards the collapse that destroyed the rest.
MINIMUM_METRIC_COVERAGE = 0.80


def _clip(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0)) if np.isfinite(value) else float("nan")


def _mean(values) -> float:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    return float(finite.mean()) if len(finite) else float("nan")


def _band(values) -> float:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    return float(finite.max() - finite.min()) if len(finite) else float("nan")


def _canonical_rows(embedding: np.ndarray, tiebreak: np.ndarray | None = None) -> np.ndarray:
    """Return the permutation putting rows in lexicographic order of their coordinates.

    Coordinates alone leave bit-identical rows tied, and `np.lexsort` then falls back to
    input position. `tiebreak` orders those rows by the category the caller is about to
    score, so two duplicate rows carrying different categories are separated by content
    rather than by where the caller happened to put them.
    """
    keys = [embedding[:, column] for column in range(embedding.shape[1] - 1, -1, -1)]
    if tiebreak is not None:
        keys.insert(0, np.unique(np.asarray(tiebreak).astype(str), return_inverse=True)[1])
    return np.lexsort(tuple(keys))


def _stratified_sample(
    embedding: np.ndarray, labels: np.ndarray, maximum: int, seed: int
) -> np.ndarray:
    """Draw a deterministic, label-stratified subsample keyed on row content, not row position.

    Drawing from positions in input order would make every silhouette depend on how the
    caller happened to order the evaluation cohort, so candidates are ranked canonically
    before the frozen RNG selects among them. The rank is keyed on the row's coordinates
    *and* its category: coordinates alone leave duplicate rows tied, and the leftover pool
    spans categories, so a purely coordinate-derived rank still let a row permutation swap
    which category entered the sample.
    """
    if len(labels) <= maximum:
        return np.arange(len(labels))
    rank = np.empty(len(labels), dtype=np.int64)
    rank[_canonical_rows(embedding, labels)] = np.arange(len(labels))
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    label_values = labels.astype(str)
    unique = np.unique(label_values)
    allocation = max(1, maximum // len(unique))
    for value in unique:
        positions = np.flatnonzero(label_values == value)
        positions = positions[np.argsort(rank[positions], kind="stable")]
        selected.extend(rng.choice(positions, min(allocation, len(positions)), replace=False).tolist())
    remaining = maximum - len(selected)
    if remaining > 0:
        pool = np.setdiff1d(np.arange(len(labels)), np.asarray(selected), assume_unique=False)
        pool = pool[np.argsort(rank[pool], kind="stable")]
        selected.extend(rng.choice(pool, min(remaining, len(pool)), replace=False).tolist())
    return np.asarray(sorted(selected[:maximum]), dtype=int)


def _kmeans_partition(embedding: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    """Cluster in canonical row order and map the assignment back to input order.

    Ordinary k-means++ draws its seeds by row position, so the raw partition depends on
    input row order. Clustering the canonically sorted copy restores the row-order
    invariance the previous farthest-point initialization bought at the cost of a
    pathological, single-cluster-dominated solution.
    """
    order = _canonical_rows(embedding)
    with warnings.catch_warnings():
        # A degenerate embedding raises one ConvergenceWarning per seed per partition;
        # `effective_rank` and `ambiguous_neighbor_fraction` already report it once.
        warnings.simplefilter("ignore", ConvergenceWarning)
        sorted_assignment = KMeans(
            n_clusters=n_clusters,
            init="k-means++",
            n_init=CLUSTERING_N_INIT,
            random_state=seed,
            max_iter=300,
        ).fit_predict(embedding[order])
    assignment = np.empty(len(embedding), dtype=np.int64)
    assignment[order] = sorted_assignment
    return assignment


def _cluster_overlap(
    # [R1] ARI (Hubert & Arabie 1985) and NMI (Strehl & Ghosh 2002) -- the two universal
    # cluster-agreement statistics, reported by essentially every integration paper.
    embedding: np.ndarray, labels: np.ndarray
) -> tuple[list[float], list[float]]:
    """Return per-seed ARI and NMI against the hidden labels for the frozen scorer seeds."""
    n_clusters = len(np.unique(labels.astype(str)))
    if n_clusters < 2 or n_clusters >= len(labels):
        return [], []
    ari_values: list[float] = []
    nmi_values: list[float] = []
    for seed in CLUSTERING_SEEDS:
        predicted = _kmeans_partition(embedding, n_clusters, seed)
        ari_values.append(_clip(adjusted_rand_score(labels, predicted)))
        nmi_values.append(
            _clip(normalized_mutual_info_score(labels, predicted, average_method="arithmetic"))
        )
    return ari_values, nmi_values


def _batch_partition_ari(embedding: np.ndarray, batches: np.ndarray) -> float:
    """Score the same frozen clustering against `batch`; high means batch-driven geometry."""
    n_clusters = len(np.unique(batches.astype(str)))
    if n_clusters < 2 or n_clusters >= len(batches):
        return float("nan")
    values = [
        _clip(adjusted_rand_score(batches, _kmeans_partition(embedding, n_clusters, seed)))
        for seed in CLUSTERING_SEEDS
    ]
    return _mean(values)


def _label_asw(embedding: np.ndarray, labels: np.ndarray, maximum: int, seed: int) -> float:
    # [R2] silhouette on cell-type labels -- scIB bio panel; Tran 2020; Buttner 2019.
    if len(np.unique(labels.astype(str))) < 2:
        return float("nan")
    sample = _stratified_sample(embedding, labels, maximum, seed)
    if len(np.unique(labels[sample].astype(str))) < 2:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score = silhouette_score(embedding[sample], labels[sample].astype(str), metric="euclidean")
    return _clip((score + 1.0) / 2.0)


def _batch_asw(
    # [R2] scIB batch panel; the silhouette-based mixing statistic.
    embedding: np.ndarray,
    batches: np.ndarray,
    labels: np.ndarray,
    maximum: int,
    seed: int,
) -> float:
    """scIB batch ASW: per-cell `1 - abs(s_i)` averaged inside a label, then across labels."""
    scores: list[float] = []
    for offset, label in enumerate(sorted(np.unique(labels.astype(str)))):
        positions = np.flatnonzero(labels.astype(str) == label)
        local_batches = batches[positions].astype(str)
        if len(np.unique(local_batches)) < 2 or len(np.unique(local_batches)) >= len(positions):
            continue
        local = _stratified_sample(embedding[positions], local_batches, maximum, seed + offset)
        if len(np.unique(local_batches[local])) < 2 or len(np.unique(local_batches[local])) >= len(local):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = silhouette_samples(
                embedding[positions[local]], local_batches[local], metric="euclidean"
            )
        # Averaging per cell, not folding the mean inside the absolute value: the latter
        # lets positive and negative silhouettes cancel and is a strict upper bound.
        scores.append(float(np.mean(1.0 - np.abs(raw))))
    return _clip(_mean(scores))


def _lisi(
    # [R2] Korsunsky et al. 2019 (Harmony). ilisi = batch mixing, clisi = label purity.
    indices: np.ndarray,
    ambiguous: np.ndarray,
    batches: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float]:
    usable = ~ambiguous
    n_batches = len(np.unique(batches.astype(str)))
    n_labels = len(np.unique(labels.astype(str)))
    if usable.sum() < 2 or ambiguous.mean() > MAXIMUM_AMBIGUOUS_FRACTION:
        return float("nan"), float("nan")
    batch_lisi = inverse_simpson(indices, batches)
    label_lisi = inverse_simpson(indices, labels)
    # A single batch or a single label carries no mixing or purity information; reporting
    # 1.0 there would let a degenerate cohort claim a perfect score.
    ilisi = (
        float("nan") if n_batches < 2 else _clip(np.median((batch_lisi[usable] - 1.0) / (n_batches - 1.0)))
    )
    clisi = (
        float("nan")
        if n_labels < 2
        else _clip(np.median((n_labels - label_lisi[usable]) / (n_labels - 1.0)))
    )
    return ilisi, clisi


def _graph_connectivity(indices: np.ndarray, ambiguous: np.ndarray, labels: np.ndarray) -> float:
    # [R3] introduced by scIB; standard because the panel is, rarely computed alone.
    if ambiguous.mean() > MAXIMUM_AMBIGUOUS_FRACTION:
        return float("nan")
    n = len(indices)
    rows = np.repeat(np.arange(n), indices.shape[1])
    graph = sparse.csr_matrix((np.ones(rows.size), (rows, indices.ravel())), shape=(n, n))
    graph = graph.maximum(graph.T)
    label_values = labels.astype(str)
    scores: list[float] = []
    for label in sorted(np.unique(label_values)):
        positions = np.flatnonzero((label_values == label) & ~ambiguous)
        if len(positions) <= 1:
            continue
        components, membership = connected_components(graph[positions][:, positions], directed=False)
        largest = np.bincount(membership, minlength=components).max(initial=0)
        scores.append(largest / len(positions))
    return _clip(_mean(scores))


def _pcr_r2(embedding: np.ndarray, batches: np.ndarray) -> float:
    encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    design = encoder.fit_transform(batches.astype(str).reshape(-1, 1))
    if design.shape[1] == 0:
        return 0.0
    centered = embedding - embedding.mean(axis=0, keepdims=True)
    variances = np.var(centered, axis=0)
    if variances.sum() <= 1e-14:
        return 0.0
    model = LinearRegression().fit(design, centered)
    predicted = model.predict(design)
    residual = np.square(centered - predicted).sum(axis=0)
    total = np.square(centered).sum(axis=0)
    r2 = np.divide(total - residual, total, out=np.zeros_like(total), where=total > 1e-14)
    return _clip(np.average(np.clip(r2, 0.0, 1.0), weights=variances))


def _pcr_comparison(before: np.ndarray, after: np.ndarray, batches: np.ndarray) -> float:
    # [R3] scIB; descends from PC regression in Buttner et al. 2019.
    original = _pcr_r2(before, batches)
    corrected = _pcr_r2(after, batches)
    if original <= 1e-12:
        return 1.0 if corrected <= 1e-12 else 0.0
    return _clip((original - corrected) / original)


def _isolated_labels(batches: np.ndarray, labels: np.ndarray) -> list[str]:
    """scIB rule: labels present in the fewest batches, unless that is every label."""
    label_values = labels.astype(str)
    spread = {
        label: len(np.unique(batches.astype(str)[label_values == label]))
        for label in np.unique(label_values)
    }
    minimum = min(spread.values())
    isolated = sorted(label for label, count in spread.items() if count == minimum)
    return [] if len(isolated) == len(spread) else isolated


def _isolated_metrics(
    # [R4] scIB only, routinely dropped. isolated_label_f1 is also undefined on pancreas.
    embedding: np.ndarray,
    indices: np.ndarray,
    ambiguous: np.ndarray,
    labels: np.ndarray,
    isolated: list[str],
    neighbor_k: int,
    maximum: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return per-isolated-label F1 (kNN majority rule) and binary one-vs-rest ASW.

    Provenance, stated precisely because it is easy to get wrong: scIB's isolated-label F1
    is **not** a fixed-k neighborhood rule. It sweeps clustering resolutions and takes the
    F1 of the cluster that best matches the isolated label. This package uses a kNN
    majority rule instead, for the same reason it uses KMeans rather than Leiden for
    ARI/NMI -- the resolution sweep needs `leidenalg`, which is outside the core stack this
    package promises. So this is a real algorithmic deviation, not a parameter tweak.

    The isolated-label ASW below IS the paper-era scIB definition (binary isolated-vs-rest
    silhouette). Note that current `scib` main and `scib-metrics` have since moved to a
    full multi-label `silhouette_samples` averaged over the isolated label's cells; we pin
    the paper-era form deliberately.
    """
    label_values = labels.astype(str)
    usable = ~ambiguous
    f1_values: dict[str, float] = {}
    for label in isolated:
        truth = label_values == label
        count = int(truth.sum())
        # `k_eff` repairs a defect in OUR rule, not in scIB's. At a fixed k a label with
        # `count` cells caps its own-label neighborhood fraction at (count-1)/k, so it can
        # never cross the 0.5 majority threshold once count <= k/2: pancreas `epsilon`
        # (count=4, k=15) scored a constant 0.0 for every possible embedding, including a
        # perfect one, while still counting for 1/6 of `bio_score`.
        k_eff = min(int(neighbor_k), count - 1)
        if count < 2 or k_eff < 1 or ambiguous.mean() > MAXIMUM_AMBIGUOUS_FRACTION:
            f1_values[label] = float("nan")
            continue
        fraction = np.mean(label_values[indices[:, :k_eff]] == label, axis=1)
        prediction = fraction >= 0.5
        f1_values[label] = _clip(f1_score(truth[usable], prediction[usable], zero_division=0))

    sample = _stratified_sample(embedding, label_values, maximum, seed)
    asw_values: dict[str, float] = {}
    for label in isolated:
        membership = (label_values[sample] == label).astype(str)
        if len(np.unique(membership)) < 2:
            asw_values[label] = float("nan")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # scIB scores the isolated label against everything else as a binary
            # partition, not as one class of the full multi-class silhouette.
            raw = silhouette_score(embedding[sample], membership, metric="euclidean")
        asw_values[label] = _clip((float(raw) + 1.0) / 2.0)
    return f1_values, asw_values


def _effective_rank(embedding: np.ndarray) -> float:
    centered = embedding - embedding.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = singular**2
    if energy.sum() <= 1e-14:
        return 0.0
    # Filtering after normalization, not before: on a rank-1 embedding the trailing
    # energies are positive but their share of the total underflows to exactly 0, and
    # `0 * log(0)` made this NaN on precisely the collapsed embeddings the diagnostic
    # exists to expose (2 distinct rows over 2,455 pancreas cells: NaN, not 0.02).
    probability = energy / energy.sum()
    probability = probability[probability > 0.0]
    rank = np.exp(-(probability * np.log(probability)).sum())
    return _clip(rank / min(embedding.shape[1], embedding.shape[0] - 1))


def compute_metrics(
    embedding: np.ndarray,
    batches,
    labels,
    *,
    embedding_before: np.ndarray | None = None,
    neighbor_k: int = 15,
    lisi_k: int = 90,
    silhouette_sample_size: int = 5000,
    minimum_collapse_guard: float = 0.20,
    seed: int = 0,
    dataset: str | None = None,
    guard_null: float | None = None,
) -> dict:
    """Score a fixed evaluation cohort; labels enter here and nowhere in models."""
    embedding = np.asarray(embedding, dtype=np.float64)
    batches = np.asarray(batches).astype(str)
    labels = np.asarray(labels).astype(str)
    if embedding.ndim != 2 or len(embedding) != len(batches) or len(embedding) != len(labels):
        raise ValueError("embedding, batches, and labels are not aligned")
    if len(embedding) < 3 or not np.isfinite(embedding).all():
        raise ValueError("evaluation embedding must contain at least three finite rows")
    before = embedding if embedding_before is None else np.asarray(embedding_before, dtype=np.float64)
    if before.shape[0] != embedding.shape[0]:
        raise ValueError("embedding_before is not row-aligned")

    graph = neighbor_graph(embedding, neighbor_k)
    lisi = neighbor_graph(embedding, lisi_k)
    ari_values, nmi_values = _cluster_overlap(embedding, labels)
    ari, nmi = _mean(ari_values), _mean(nmi_values)
    ilisi, clisi = _lisi(lisi.indices, lisi.ambiguous, batches, labels)
    isolated = _isolated_labels(batches, labels)
    isolated_f1, isolated_asw = _isolated_metrics(
        embedding,
        graph.indices,
        graph.ambiguous,
        labels,
        isolated,
        neighbor_k,
        silhouette_sample_size,
        seed,
    )
    result = {
        "metrics_version": METRICS_VERSION,
        "ari": ari,
        "nmi": nmi,
        "label_asw": _label_asw(embedding, labels, silhouette_sample_size, seed),
        "clisi": clisi,
        "isolated_label_f1": _mean(isolated_f1.values()),
        "isolated_label_asw": _mean(isolated_asw.values()),
        "batch_asw": _batch_asw(embedding, batches, labels, silhouette_sample_size, seed),
        "ilisi": ilisi,
        "graph_connectivity": _graph_connectivity(graph.indices, graph.ambiguous, labels),
        "pcr_comparison": _pcr_comparison(before, embedding, batches),
        "effective_rank": _effective_rank(embedding),
        "isolated_labels": isolated,
        "isolated_label_f1_per_label": isolated_f1,
        "isolated_label_asw_per_label": isolated_asw,
        "n_eval_cells": int(len(embedding)),
        "n_batches": int(len(np.unique(batches))),
        "n_cell_types": int(len(np.unique(labels))),
        "clustering_seeds": list(CLUSTERING_SEEDS),
        "ari_per_seed": ari_values,
        "nmi_per_seed": nmi_values,
        # Worst of the two neighborhood sizes: the wider LISI graph is the easier one to
        # make ambiguous, and a reader should see the larger number.
        "ambiguous_neighbor_fraction": float(max(graph.ambiguous.mean(), lisi.ambiguous.mean())),
    }
    result["bio_score"] = _clip(_mean(result[key] for key in BIO_KEYS))
    result["batch_score"] = _clip(_mean(result[key] for key in BATCH_KEYS))
    result["overall_score"] = _clip(0.60 * result["bio_score"] + 0.40 * result["batch_score"])

    # Same aggregation as the headline, recomputed per clustering seed, so the reader sees
    # exactly how much of the published score is scorer noise.
    per_seed_overall = [
        _clip(
            0.60
            * _clip(
                _mean(
                    [seed_ari, seed_nmi]
                    + [result[key] for key in BIO_KEYS if key not in ("ari", "nmi")]
                )
            )
            + 0.40 * result["batch_score"]
        )
        for seed_ari, seed_nmi in zip(ari_values, nmi_values)
    ]
    result["overall_score_per_seed"] = per_seed_overall
    result["repeatability_band"] = _band(per_seed_overall)

    geometry_noncollapsed = float(np.var(embedding, axis=0).sum() > 1e-12)
    raw_guard = _clip(
        geometry_noncollapsed * _mean(result[key] for key in ("ari", "nmi", "label_asw", "clisi"))
    )
    if guard_null is not None:
        null, null_source = float(guard_null), "explicit"
    elif dataset in GUARD_NULL_REFERENCE:
        null, null_source = GUARD_NULL_REFERENCE[dataset], "dataset"
    else:
        null, null_source = DEFAULT_GUARD_NULL, "default"
    # A random embedding already scores ~0.30 raw from label-frequency skew alone, so the
    # guard is rescaled to "fraction of the way from chance to perfect".
    result["collapse_guard_raw"] = raw_guard
    result["collapse_guard_null"] = null
    result["collapse_guard_null_source"] = null_source
    result["collapse_guard"] = _clip((raw_guard - null) / (1.0 - null)) if null < 1.0 else float("nan")
    result["collapse_guard_threshold"] = float(minimum_collapse_guard)
    result["collapse_guard_pass"] = bool(
        np.isfinite(result["collapse_guard"]) and result["collapse_guard"] >= minimum_collapse_guard
    )

    batch_ari = _batch_partition_ari(embedding, batches)
    result["batch_partition_ari"] = batch_ari
    result["batch_partition_ari_ceiling"] = float(BATCH_PARTITION_ARI_CEILING)
    result["batch_structure_pass"] = bool(
        np.isfinite(batch_ari) and batch_ari <= BATCH_PARTITION_ARI_CEILING
    )
    result["guards_pass"] = bool(result["collapse_guard_pass"] and result["batch_structure_pass"])

    finite_metric_count = sum(np.isfinite(result[key]) for key in BIO_KEYS + BATCH_KEYS)
    result["metric_coverage"] = float(finite_metric_count / len(BIO_KEYS + BATCH_KEYS))

    # ---------------------------------------------------------------- score validity --
    # A headline cannot be computed from a partial metric panel. When an embedding is
    # degenerate enough that the neighbourhood metrics correctly drop out, the survivors
    # are exactly the ones that SATURATE on degeneracy: an all-zeros embedding leaves
    # `batch_asw = 1.0` (every silhouette is 0, so 1 - |0| = 1) and `pcr_comparison = 1.0`
    # (all batch variance removed -- by removing all variance), giving `batch_score = 1.0`
    # and a headline of 0.55 on lung against an honest 0.596. Averaging over whichever
    # metrics survived silently rewards the collapse that destroyed the others.
    #
    # So: below the coverage floor there is no headline. The component metrics stay
    # visible for diagnosis, `score_valid` is False, and the aggregate serializes to null.
    result["metric_coverage_floor"] = float(MINIMUM_METRIC_COVERAGE)
    embedding_variance = float(np.var(embedding, axis=0).sum())
    result["embedding_total_variance"] = embedding_variance
    result["embedding_is_degenerate"] = bool(embedding_variance <= 1e-12)
    result["score_valid"] = bool(
        result["metric_coverage"] >= MINIMUM_METRIC_COVERAGE
        and not result["embedding_is_degenerate"]
    )
    if not result["score_valid"]:
        result["score_invalid_reason"] = (
            "degenerate embedding (zero total variance)"
            if result["embedding_is_degenerate"]
            else f"metric_coverage {result['metric_coverage']:.2f} is below the "
                 f"{MINIMUM_METRIC_COVERAGE:.2f} floor; too many metrics are undefined to "
                 f"aggregate a headline"
        )
        for key in ("bio_score", "batch_score", "overall_score"):
            result[key] = float("nan")
        result["overall_score_per_seed"] = [float("nan")] * len(per_seed_overall)
        result["repeatability_band"] = float("nan")
    return result
