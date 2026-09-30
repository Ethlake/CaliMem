"""Unintegrated PCA negative control.

The reference PCA basis is fit on the curated training cells and query cells are
projected into it. No batch correction whatsoever -- this is the floor every corrector
must clear, and the reference against which `pcr_comparison` measures batch-variance
removal. A `pca` score is *not* a valid uncurated baseline for a corrected model: read
`agent_docs/task_reference.md` before using it as one.
"""

from __future__ import annotations

from ._common import FrozenPCA
from .base import IntegrationInput, IntegrationModel, IntegrationResult


class UnintegratedPCA(IntegrationModel):
    key = "pca"

    def fit(self, reference: IntegrationInput) -> "UnintegratedPCA":
        self.pca_ = FrozenPCA(self.n_components, self.seed).fit(reference.X)
        self.fitted_ = True
        return self

    def transform(self, query: IntegrationInput) -> IntegrationResult:
        self._require_fitted()
        embedding = self.pca_.transform(query.X)
        return IntegrationResult(
            embedding,
            {**self._base_metadata(), "backend": "sklearn", **self.pca_.metadata},
            query.obs_names.copy(),
        ).validate(query.X.shape[0], query.obs_names)
