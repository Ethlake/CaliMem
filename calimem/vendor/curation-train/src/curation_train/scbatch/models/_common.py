"""Numerical helpers shared by the frozen models.

The central object here is :class:`FrozenPCA`: a PCA that is **fit once on the reference
(curated training) cells** and then applied out-of-sample to query cells. Every model in
this package embeds through it, so the feature geometry a query cell lands in is a
property of the curated reference -- which is precisely what makes training-data curation
load-bearing in this benchmark.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA


def dense_float32(X) -> np.ndarray:
    if sparse.issparse(X):
        return X.toarray().astype(np.float32, copy=False)
    return np.asarray(X, dtype=np.float32)


class FrozenPCA:
    """Centered PCA fit on a reference matrix, with an explicit out-of-sample transform.

    Always centered, regardless of whether the caller passed a sparse or dense matrix.
    The previous implementation switched between :class:`~sklearn.decomposition.PCA` and
    :class:`~sklearn.decomposition.TruncatedSVD` by storage format, which silently
    switched between centered PCA and uncentered SVD -- two different embeddings for the
    same data, selectable by how a curated artifact happened to be written. Densifying the
    feature-masked matrix costs a few hundred MB at these sizes and removes that entire
    class of ambiguity.
    """

    def __init__(self, n_components: int = 50, seed: int = 0) -> None:
        self.n_components = int(n_components)
        self.seed = int(seed)

    def fit(self, X) -> "FrozenPCA":
        values = dense_float32(X)
        maximum = min(values.shape[0] - 1, values.shape[1], self.n_components)
        if maximum < 2:
            raise ValueError(
                f"reference matrix {values.shape} is too small for a two-dimensional embedding"
            )
        model = PCA(n_components=maximum, svd_solver="randomized", random_state=self.seed)
        model.fit(values)
        self.model_ = model
        self.computed_components_ = int(maximum)
        self.zero_padded_components_ = int(self.n_components - maximum)
        self.explained_variance_ratio_ = float(model.explained_variance_ratio_.sum())
        return self

    def transform(self, X) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise RuntimeError("FrozenPCA.transform called before fit")
        result = np.asarray(self.model_.transform(dense_float32(X)), dtype=np.float32)
        if self.zero_padded_components_:
            # Keep the embedding width constant across datasets so downstream metric
            # parameters (neighbour counts, silhouette) see one fixed geometry.
            result = np.pad(result, ((0, 0), (0, self.zero_padded_components_)))
        return result

    @property
    def metadata(self) -> dict:
        return {
            "n_components": self.n_components,
            "computed_components": getattr(self, "computed_components_", None),
            "zero_padded_components": getattr(self, "zero_padded_components_", None),
            "explained_variance_ratio": getattr(self, "explained_variance_ratio_", None),
            "pca": "centered, randomized SVD solver, fit on reference cells only",
        }


def l2_normalize(values: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, 1e-12)


def batch_design(batches: np.ndarray, categories: list[str]) -> np.ndarray:
    """One-hot design over a FIXED reference category order.

    Query cells whose batch never appears in the reference get an all-zero row, i.e. no
    correction rather than a wrong one. The caller reports how many such cells there were.
    """
    lookup = {value: index for index, value in enumerate(categories)}
    design = np.zeros((len(batches), len(categories)), dtype=np.float64)
    for row, value in enumerate(np.asarray(batches).astype(str)):
        column = lookup.get(value)
        if column is not None:
            design[row, column] = 1.0
    return design
