"""Harmony: native implementation with Symphony-style query mapping.

Faithful to Korsunsky et al., "Fast, sensitive and accurate integration of single-cell
data with Harmony", *Nat Methods* 16, 1289-1296 (2019): maximum-diversity soft k-means
followed by a ridge-regularised, cluster-weighted linear correction, iterated. Query cells
are mapped with the reference's centroids and the reference's correction operators, which
is the query-mapping construction of Symphony (Kang et al., *Nat Commun* 12, 5890, 2021).

**Why native rather than `harmonypy`.** The previous wrapper shipped a "Harmony-lite"
fallback that omitted the diversity penalty and ran *hard* k-means. Without that penalty
k-means simply recovers the batches as clusters, so the per-cluster batch offsets it then
subtracts are ~0 and the correction is a structural no-op: on the immune dataset the
median cluster was 100% single-batch at every iteration. Because `harmonypy` was also
commented out of `requirements.txt`, the package's own published `harmony` numbers were
produced by that no-op while being attributed to Korsunsky 2019. A native implementation
removes the two-backend ambiguity entirely, keeps the install to the core scientific
stack, and matches how the sibling perturbation task ports GEARS rather than depending on
`cell-gears`. `harmonypy` is GPL-3.0; this package is MIT.

The diversity penalty is the mechanism that makes Harmony work, so it is the part that had
to be right:

    R[k, i] proportional to exp(-2 (1 - y_k . z_i) / sigma) * prod_b (E[k,b] / O[k,b])^theta

where `O` is the observed and `E` the expected batch mass per cluster. A cluster that has
become batch-pure is penalised until it takes cells from the other batches.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from ._common import FrozenPCA, batch_design, l2_normalize
from .base import IntegrationInput, IntegrationModel, IntegrationResult


class Harmony(IntegrationModel):
    key = "harmony"

    def __init__(
        self,
        *,
        n_components: int = 50,
        seed: int = 0,
        max_iter: int = 10,
        n_clusters: int = 20,
        sigma: float = 0.1,
        theta: float = 2.0,
        ridge_lambda: float = 1.0,
        cluster_iter: int = 20,
        tol: float = 1e-4,
    ) -> None:
        super().__init__(n_components=n_components, seed=seed)
        self.max_iter = int(max_iter)
        self.n_clusters = int(n_clusters)
        self.sigma = float(sigma)
        self.theta = float(theta)
        self.ridge_lambda = float(ridge_lambda)
        self.cluster_iter = int(cluster_iter)
        self.tol = float(tol)

    # ------------------------------------------------------------------ clustering ---
    def _assign(self, Z_cos: np.ndarray, centroids: np.ndarray, design: np.ndarray,
                diversity: bool) -> np.ndarray:
        """Soft assignment R (n x k), optionally with Harmony's diversity penalty."""
        distance = 2.0 * (1.0 - Z_cos @ centroids.T)          # cosine distance, in [0, 4]
        logits = -distance / max(self.sigma, 1e-12)
        logits -= logits.max(axis=1, keepdims=True)
        R = np.exp(logits)
        R /= np.maximum(R.sum(axis=1, keepdims=True), 1e-12)
        if not diversity or design.shape[1] == 0:
            return R
        n = len(Z_cos)
        batch_fraction = design.sum(axis=0) / max(n, 1)       # (B,)
        for _ in range(self.cluster_iter):
            observed = R.T @ design                            # (k, B) mass per cluster/batch
            expected = R.sum(axis=0)[:, None] * batch_fraction[None, :]
            ratio = (expected + 1e-12) / (observed + 1e-12)
            # One penalty factor per cell, from the batch that cell belongs to.
            penalty = np.exp(self.theta * np.log(ratio) @ design.T).T   # (n, k)
            candidate = R * penalty
            candidate /= np.maximum(candidate.sum(axis=1, keepdims=True), 1e-12)
            shift = float(np.abs(candidate - R).max())
            R = candidate
            if shift < self.tol:
                break
        return R

    def _centroids(self, Z_cos: np.ndarray, R: np.ndarray) -> np.ndarray:
        return l2_normalize(R.T @ Z_cos)

    # ------------------------------------------------------------------- correction --
    def _ridge_operators(self, Z: np.ndarray, R: np.ndarray, design: np.ndarray) -> list[np.ndarray]:
        """Per-cluster ridge solutions W_k with the intercept row zeroed.

        Zeroing the intercept is what makes this a *batch* correction rather than a
        recentring: only the batch-attributable part of each cluster's location is removed.
        """
        phi = np.hstack([np.ones((len(Z), 1)), design])         # (n, 1+B)
        penalty = self.ridge_lambda * np.eye(phi.shape[1])
        penalty[0, 0] = 0.0                                     # never penalise the intercept
        operators = []
        for k in range(R.shape[1]):
            weights = R[:, k]
            weighted = phi * weights[:, None]
            gram = phi.T @ weighted + penalty
            W = np.linalg.solve(gram, weighted.T @ Z)
            W[0, :] = 0.0
            operators.append(W)
        return operators

    @staticmethod
    def _apply(Z: np.ndarray, R: np.ndarray, design: np.ndarray,
               operators: list[np.ndarray]) -> np.ndarray:
        phi = np.hstack([np.ones((len(Z), 1)), design])
        corrected = Z.copy()
        for k, W in enumerate(operators):
            corrected -= R[:, k][:, None] * (phi @ W)
        return corrected

    # -------------------------------------------------------------------------- fit --
    def fit(self, reference: IntegrationInput) -> "Harmony":
        self.pca_ = FrozenPCA(self.n_components, self.seed).fit(reference.X)
        Z = self.pca_.transform(reference.X).astype(np.float64)
        batches = np.asarray(reference.batch).astype(str)
        self.batch_categories_ = sorted(np.unique(batches).tolist())
        design = batch_design(batches, self.batch_categories_)

        k = int(min(self.n_clusters, max(2, len(Z) // 30)))
        Z_cos = l2_normalize(Z)
        centroids = l2_normalize(
            KMeans(n_clusters=k, n_init=10, random_state=self.seed, max_iter=300)
            .fit(Z_cos)
            .cluster_centers_
        )

        corrected = Z.copy()
        self.batch_purity_ = []
        for _ in range(self.max_iter):
            corrected_cos = l2_normalize(corrected)
            R = self._assign(corrected_cos, centroids, design, diversity=True)
            centroids = self._centroids(corrected_cos, R)
            operators = self._ridge_operators(Z, R, design)
            candidate = self._apply(Z, R, design, operators)
            # Diagnostic: median per-cluster batch purity. A faithful Harmony drives this
            # DOWN; the old lite implementation left it pinned at 1.0.
            mass = R.T @ design
            self.batch_purity_.append(
                float(np.median(mass.max(axis=1) / np.maximum(mass.sum(axis=1), 1e-12)))
            )
            shift = float(np.abs(candidate - corrected).max())
            corrected = candidate
            if shift < self.tol:
                break

        self.centroids_ = centroids
        self.operators_ = operators
        self.n_clusters_used_ = int(k)
        self.n_iterations_ = len(self.batch_purity_)
        self.fitted_ = True
        return self

    def transform(self, query: IntegrationInput) -> IntegrationResult:
        self._require_fitted()
        Z = self.pca_.transform(query.X).astype(np.float64)
        batches = np.asarray(query.batch).astype(str)
        design = batch_design(batches, self.batch_categories_)
        unmatched = int((design.sum(axis=1) == 0).sum())
        # Reference centroids give the soft assignment (no diversity penalty on the query:
        # the cluster structure is a property of the reference, not something the query
        # gets to renegotiate). Reference ridge operators supply the correction, so 100%
        # of the integration map is learned from curated training cells.
        R = self._assign(l2_normalize(Z), self.centroids_, design, diversity=False)
        corrected = self._apply(Z, R, design, self.operators_)
        return IntegrationResult(
            corrected.astype(np.float32),
            {
                **self._base_metadata(),
                "backend": "native Harmony (Korsunsky 2019) + Symphony-style query mapping",
                **self.pca_.metadata,
                "max_iter": self.max_iter,
                "n_iterations": self.n_iterations_,
                "n_clusters": self.n_clusters,
                "n_clusters_used": self.n_clusters_used_,
                "sigma": self.sigma,
                "theta": self.theta,
                "ridge_lambda": self.ridge_lambda,
                "reference_batches": self.batch_categories_,
                "median_cluster_batch_purity_per_iteration": self.batch_purity_,
                "query_cells_without_reference_batch": unmatched,
            },
            query.obs_names.copy(),
        ).validate(query.X.shape[0], query.obs_names)
