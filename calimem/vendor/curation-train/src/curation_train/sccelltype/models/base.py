"""Minimal model contract shared by every annotation baseline."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse


Matrix = np.ndarray | sparse.spmatrix


def as_csr(matrix: Matrix) -> sparse.csr_matrix:
    return matrix.tocsr() if sparse.issparse(matrix) else sparse.csr_matrix(matrix)


def as_dense(matrix: Matrix, dtype: np.dtype = np.float32) -> np.ndarray:
    values = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    return values.astype(dtype, copy=False)


def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(scores, dtype=np.float64) / max(float(temperature), 1e-8)
    if scaled.ndim == 1:
        scaled = np.column_stack([-scaled, scaled])
    scaled -= scaled.max(axis=1, keepdims=True)
    values = np.exp(scaled)
    return values / values.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Prediction:
    """Aligned classifier output used by metrics and the runner."""

    labels: np.ndarray
    confidence: np.ndarray
    probabilities: np.ndarray
    classes: np.ndarray

    def reject(self, threshold: float, unknown_label: str = "unknown") -> "Prediction":
        labels = self.labels.astype(object, copy=True)
        labels[self.confidence < threshold] = unknown_label
        return Prediction(labels.astype(str), self.confidence, self.probabilities, self.classes)


class BaseCellTypeModel(ABC):
    """Fit/predict-probability interface with deterministic metadata."""

    name = "base"
    # Whether `Prediction.confidence` is the posterior of the emitted label, i.e.
    # `probabilities[row, classes == labels[row]]`. A model whose decision rule is
    # not an argmax over `probabilities` -- an uncalibrated SVM fallback softmaxes a
    # decision function rather than emitting a posterior --
    # sets this False so that likelihood-style calibration statistics computed from
    # `probabilities` are not read as statements about the confidence that drives
    # rejection. Overridable per instance once `fit` knows which path it took.
    confidence_is_posterior: bool = True

    def __init__(self, *, seed: int = 0, **_: Any):
        self.seed = int(seed)
        self.classes_: np.ndarray | None = None

    @abstractmethod
    def fit(
        self,
        X: Matrix,
        y: np.ndarray,
        *,
        X_val: Matrix | None = None,
        y_val: np.ndarray | None = None,
    ) -> "BaseCellTypeModel":
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, X: Matrix) -> np.ndarray:
        raise NotImplementedError

    def predict(self, X: Matrix) -> Prediction:
        if self.classes_ is None:
            raise RuntimeError("model is not fitted")
        probabilities = np.asarray(self.predict_proba(X), dtype=np.float64)
        if probabilities.shape != (X.shape[0], len(self.classes_)):
            raise ValueError("predict_proba returned an invalid shape")
        winners = probabilities.argmax(axis=1)
        return Prediction(
            labels=self.classes_[winners].astype(str),
            confidence=probabilities[np.arange(len(winners)), winners],
            probabilities=probabilities,
            classes=self.classes_.astype(str),
        )

    def parameters(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "confidence_is_posterior": bool(self.confidence_is_posterior),
        }

