"""Deterministic nearest-neighbor helpers shared by the metrics."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.spatial.distance import cdist

# Distance-matrix cells materialized at once; bounds peak memory on large cohorts.
_CHUNK_ELEMENTS = 2_000_000


class NeighborGraph(NamedTuple):
    """Neighbor indices plus the rows whose k-th neighbor is not uniquely determined."""

    indices: np.ndarray
    ambiguous: np.ndarray


def _unique_rows(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group identical embedding rows; group ids follow a canonical order of row content."""
    unique, inverse = np.unique(value, axis=0, return_inverse=True)
    return unique, np.asarray(inverse, dtype=np.int64).ravel()


def _nearest_groups(unique: np.ndarray, m: int) -> np.ndarray:
    """Return each distinct row's m nearest distinct rows, ordered by (distance, content order)."""
    total = len(unique)
    result = np.empty((total, m), dtype=np.int64)
    step = max(1, int(_CHUNK_ELEMENTS // max(total, 1)))
    for start in range(0, total, step):
        stop = min(start + step, total)
        block = cdist(unique[start:stop], unique, metric="euclidean")
        if m >= total:
            candidate = np.tile(np.arange(total, dtype=np.int64), (stop - start, 1))
        else:
            partitioned = np.argpartition(block, m, axis=1)[:, : m + 1]
            candidate = partitioned[:, :m]
            distance = np.take_along_axis(block, candidate, axis=1)
            excluded = np.take_along_axis(block, partitioned[:, m : m + 1], axis=1).ravel()
            # A distance tie straddling the cutoff cannot be resolved from the partition
            # alone, so those rows fall back to an exact ordering of every candidate.
            straddling = np.flatnonzero(distance.max(axis=1) >= excluded)
            for row in straddling:
                candidate[row] = np.argsort(block[row], kind="stable")[:m]
        distance = np.take_along_axis(block, candidate, axis=1)
        # Group ids follow row content, so ordering ties by id is a content-derived
        # tie-break rather than the usual input-row-position tie-break.
        order = np.lexsort((candidate, distance))
        result[start:stop] = np.take_along_axis(candidate, order, axis=1)
    return result


def neighbor_graph(embedding: np.ndarray, k: int) -> NeighborGraph:
    """Build exact Euclidean k-NN indices with a content-derived, row-order-invariant tie-break.

    A row is flagged ambiguous when its k-th neighbor falls inside a group of identical
    embedding rows that is only partly included: the neighborhood then depends on input
    row order alone, and neighbor-based metrics must not pretend otherwise.
    """
    value = np.asarray(embedding, dtype=np.float64)
    if value.ndim != 2 or len(value) < 2:
        raise ValueError("embedding must contain at least two rows")
    k = min(int(k), len(value) - 1)
    unique, group = _unique_rows(value)
    counts = np.bincount(group, minlength=len(unique))
    ordered_rows = np.argsort(group, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    nearest = _nearest_groups(unique, min(len(unique), k + 1))

    if counts.max() == 1:
        # Fast path for the ordinary case: distinct rows admit no ambiguity at all.
        representative = ordered_rows[bounds[:-1]]
        indices = representative[nearest[group, 1 : k + 1]]
        return NeighborGraph(indices, np.zeros(len(value), dtype=bool))

    members = [ordered_rows[bounds[index] : bounds[index + 1]] for index in range(len(unique))]
    indices = np.empty((len(value), k), dtype=np.int64)
    ambiguous = np.zeros(len(value), dtype=bool)
    for index in range(len(unique)):
        chain = nearest[index]
        sizes = np.concatenate([[counts[index] - 1], counts[chain[1:]]])
        cumulative = np.cumsum(sizes)
        cutoff = int(np.searchsorted(cumulative, k, side="left"))
        undetermined = bool(cumulative[cutoff] > k and sizes[cutoff] > 1)
        rest = np.concatenate([members[other] for other in chain[1:]]) if len(chain) > 1 else np.empty(0, np.int64)
        same = members[index]
        for position, row in enumerate(same):
            candidate = np.concatenate([np.delete(same, position), rest])
            indices[row] = candidate[:k]
            ambiguous[row] = undetermined
    return NeighborGraph(indices, ambiguous)


def neighbor_indices(embedding: np.ndarray, k: int) -> np.ndarray:
    """Return only the k-NN index matrix; see `neighbor_graph` for the ambiguity flags."""
    return neighbor_graph(embedding, k).indices


def inverse_simpson(indices: np.ndarray, categories: np.ndarray) -> np.ndarray:
    _, codes = np.unique(np.asarray(categories).astype(str), return_inverse=True)
    codes = np.asarray(codes).ravel()
    result = np.empty(len(indices), dtype=np.float64)
    for row, neighbors in enumerate(indices):
        counts = np.bincount(codes[neighbors])
        probability = counts[counts > 0] / len(neighbors)
        result[row] = 1.0 / np.square(probability).sum()
    return result
