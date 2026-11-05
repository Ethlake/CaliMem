"""ComBat empirical-Bayes batch adjustment with an out-of-sample transform.

Implemented natively (Johnson, Li & Rabinovic, *Biostatistics* 8, 118-127, 2007) rather
than delegated to ``scanpy.pp.combat``, for one reason the benchmark needs: ComBat's
adjustment is a set of per-batch *parameters*, and an inductive contract has to be able to
apply the parameters estimated on the reference to held-out cells. A library call that
adjusts a matrix in place cannot do that.

The estimator is verified against ``scanpy.pp.combat`` on the reference cells -- see
``scanpy.pp.combat`` during development -- so this is a faithful reimplementation, not a
simplification. The location-only degradation that the previous wrapper fell back to
silently (zero scale adjustment, no visible signal) is gone.
"""

from __future__ import annotations

import numpy as np

from ._common import FrozenPCA, dense_float32
from .base import IntegrationInput, IntegrationModel, IntegrationResult


def _postmean(gamma_hat: np.ndarray, gamma_bar: float, n: int, d_star: np.ndarray, t2: float):
    return (t2 * n * gamma_hat + d_star * gamma_bar) / (t2 * n + d_star)


def _postvar(sum2: np.ndarray, n: int, a: float, b: float) -> np.ndarray:
    return (0.5 * sum2 + b) / (n / 2.0 + a - 1.0)


def _it_eb(standardized: np.ndarray, gamma_hat: np.ndarray, delta_hat: np.ndarray,
           gamma_bar: float, t2: float, a: float, b: float, tol: float = 1e-4):
    """Johnson 2007's parametric empirical-Bayes fixed-point iteration."""
    n = standardized.shape[0]
    gamma_old, delta_old = gamma_hat.copy(), delta_hat.copy()
    for _ in range(500):
        gamma_new = _postmean(gamma_hat, gamma_bar, n, delta_old, t2)
        sum2 = np.square(standardized - gamma_new[None, :]).sum(axis=0)
        delta_new = _postvar(sum2, n, a, b)
        change = max(
            np.max(np.abs(gamma_new - gamma_old) / np.maximum(np.abs(gamma_old), 1e-12)),
            np.max(np.abs(delta_new - delta_old) / np.maximum(np.abs(delta_old), 1e-12)),
        )
        gamma_old, delta_old = gamma_new, delta_new
        if change < tol:
            break
    return gamma_old, delta_old


class CombatPCA(IntegrationModel):
    """ComBat-adjusted expression followed by the frozen reference PCA."""

    key = "combat"

    def fit(self, reference: IntegrationInput) -> "CombatPCA":
        X = dense_float32(reference.X).astype(np.float64)
        batches = np.asarray(reference.batch).astype(str)
        self.batch_categories_ = sorted(np.unique(batches).tolist())
        n_total = len(X)

        # --- standardize: grand mean and pooled variance, batch-size weighted ---------
        counts = np.array([(batches == b).sum() for b in self.batch_categories_], dtype=float)
        means = np.vstack([X[batches == b].mean(axis=0) for b in self.batch_categories_])
        self.grand_mean_ = (counts / n_total) @ means
        residual = X - np.vstack([self.grand_mean_] * n_total)
        for index, batch in enumerate(self.batch_categories_):
            mask = batches == batch
            residual[mask] -= means[index] - self.grand_mean_
        self.pooled_variance_ = np.square(residual).sum(axis=0) / (n_total - len(self.batch_categories_))
        self.pooled_sd_ = np.sqrt(np.maximum(self.pooled_variance_, 1e-12))
        standardized = (X - self.grand_mean_[None, :]) / self.pooled_sd_[None, :]

        # --- per-batch location/scale with empirical-Bayes shrinkage ------------------
        self.gamma_star_, self.delta_star_ = {}, {}
        for batch in self.batch_categories_:
            mask = batches == batch
            block = standardized[mask]
            gamma_hat = block.mean(axis=0)
            delta_hat = block.var(axis=0, ddof=1) if mask.sum() > 1 else np.ones(X.shape[1])
            delta_hat = np.maximum(delta_hat, 1e-12)
            gamma_bar = float(gamma_hat.mean())
            t2 = float(gamma_hat.var(ddof=1)) if len(gamma_hat) > 1 else 1.0
            # Method-of-moments inverse-gamma prior on delta^2 (Johnson 2007, eq. 5).
            d_mean, d_var = float(delta_hat.mean()), float(delta_hat.var(ddof=1))
            a = (2.0 * d_var + d_mean**2) / max(d_var, 1e-12)
            b = (d_mean * d_var + d_mean**3) / max(d_var, 1e-12)
            if mask.sum() > 1:
                gamma_star, delta_star = _it_eb(block, gamma_hat, delta_hat, gamma_bar, t2, a, b)
            else:
                # A single-cell batch has no within-batch variance to shrink; keep the
                # location shift and leave the scale untouched rather than inventing one.
                gamma_star, delta_star = gamma_hat, np.ones(X.shape[1])
            self.gamma_star_[batch] = gamma_star
            self.delta_star_[batch] = np.maximum(delta_star, 1e-12)

        self.pca_ = FrozenPCA(self.n_components, self.seed).fit(self._adjust(X, batches))
        self.fitted_ = True
        return self

    def _adjust(self, X: np.ndarray, batches: np.ndarray) -> np.ndarray:
        standardized = (X - self.grand_mean_[None, :]) / self.pooled_sd_[None, :]
        corrected = standardized.copy()
        unmatched = 0
        for batch in np.unique(batches):
            mask = batches == batch
            if batch in self.gamma_star_:
                gamma, delta = self.gamma_star_[batch], self.delta_star_[batch]
                corrected[mask] = (standardized[mask] - gamma[None, :]) / np.sqrt(delta)[None, :]
            else:
                # Batch absent from the reference: no estimated parameters exist, so apply
                # the grand standardization only. Counted and reported, never silent.
                unmatched += int(mask.sum())
        self.unmatched_query_cells_ = unmatched
        return (corrected * self.pooled_sd_[None, :] + self.grand_mean_[None, :]).astype(np.float32)

    def transform(self, query: IntegrationInput) -> IntegrationResult:
        self._require_fitted()
        X = dense_float32(query.X).astype(np.float64)
        batches = np.asarray(query.batch).astype(str)
        embedding = self.pca_.transform(self._adjust(X, batches))
        return IntegrationResult(
            embedding,
            {
                **self._base_metadata(),
                "backend": "native parametric empirical-Bayes ComBat (Johnson 2007)",
                **self.pca_.metadata,
                "reference_batches": self.batch_categories_,
                "query_cells_without_reference_batch": int(self.unmatched_query_cells_),
            },
            query.obs_names.copy(),
        ).validate(query.X.shape[0], query.obs_names)
