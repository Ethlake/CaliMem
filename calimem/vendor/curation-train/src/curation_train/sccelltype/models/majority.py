"""The non-informative negative control.

`majority` predicts the training class prior for every cell. It exists so that a curation
"gain" can be checked against the score a model achieves while learning nothing from the
expression matrix at all: on every shipped dataset its macro F1 is near zero (0.032 on
pancreas_crosstech, 0.107 on pbmc_crossprotocol, 0.000 on pbmc_open_set) and its
null-curation band is exactly 0.0, because its prediction does not depend on which cells
were retained.
"""
from __future__ import annotations

import numpy as np

from .base import BaseCellTypeModel, Matrix


class MajorityClassifier(BaseCellTypeModel):
    """Non-informative class-prior control."""

    name = "majority"

    def fit(self, X: Matrix, y: np.ndarray, **_: object) -> "MajorityClassifier":
        self.classes_, counts = np.unique(np.asarray(y, dtype=str), return_counts=True)
        self.prior_ = counts / counts.sum()
        return self

    def predict_proba(self, X: Matrix) -> np.ndarray:
        return np.tile(self.prior_, (X.shape[0], 1))
