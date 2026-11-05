"""Strong linear SVM and multinomial logistic-regression baselines."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .base import BaseCellTypeModel, Matrix, as_csr


class LinearSVMClassifier(BaseCellTypeModel):
    """Linear SVM, the strongest overall model in Abdelaal et al. (2019).

    That ranking is a property of their benchmark, not of this one: on the
    measured leaderboard in `models/README.md` it wins no dataset outright, is
    last of the five real models on `pbmc_crossprotocol`, and fails the open-set
    known-call guard.
    """

    name = "svm"

    def __init__(self, *, C: float = 1.0, calibration_folds: int = 3, **kwargs: object):
        super().__init__(**kwargs)
        self.C = float(C)
        self.calibration_folds = int(calibration_folds)

    def fit(self, X: Matrix, y: np.ndarray, **_: object) -> "LinearSVMClassifier":
        y = np.asarray(y, dtype=str)
        base = LinearSVC(
            C=self.C,
            class_weight="balanced",
            dual="auto",
            max_iter=10_000,
            random_state=self.seed,
        )
        # `CalibratedClassifierCV(cv=k)` stratifies, so it raises whenever any class has
        # fewer than k training rows. That is reachable from the runner's own diagnostic
        # `--max-train-cells` flag and from any curation that thins a rare label, and it
        # surfaced as an opaque sklearn-internal error. Degrade deliberately instead:
        # clamp the folds to what the smallest class supports, and below two rows fall
        # back to an uncalibrated softmax over the decision function. The effective
        # setting is reported so a run is never silently non-comparable.
        smallest_class = int(np.bincount(np.unique(y, return_inverse=True)[1]).min())
        self.effective_folds_ = max(2, min(self.calibration_folds, smallest_class))
        self.calibrated_ = smallest_class >= 2
        if self.calibrated_:
            self.estimator_ = CalibratedClassifierCV(
                base,
                method="sigmoid",
                cv=self.effective_folds_,
                ensemble=False,
                n_jobs=-1,
            )
        else:
            self.effective_folds_ = 0
            self.estimator_ = base
        self.confidence_is_posterior = self.calibrated_
        self.estimator_.fit(as_csr(X), y)
        self.classes_ = self.estimator_.classes_.astype(str)
        return self

    def predict_proba(self, X: Matrix) -> np.ndarray:
        X = as_csr(X)
        if self.calibrated_:
            return self.estimator_.predict_proba(X)
        # Uncalibrated fallback: softmax over the decision function. Documented as such;
        # `confidence_is_posterior` is False so calibration metrics are not over-claimed.
        scores = np.atleast_2d(self.estimator_.decision_function(X))
        if scores.shape[1] == 1:                      # binary: sklearn returns one column
            scores = np.hstack([-scores, scores])
        scores = scores - scores.max(axis=1, keepdims=True)
        exponentiated = np.exp(scores)
        return exponentiated / exponentiated.sum(axis=1, keepdims=True)

    def parameters(self) -> dict[str, object]:
        calibrated = getattr(self, "calibrated_", True)
        return {
            **super().parameters(),
            "C": self.C,
            "class_weight": "balanced",
            "confidence": (
                "training-only sigmoid CalibratedClassifierCV posterior"
                if calibrated
                else "softmax over decision_function (uncalibrated fallback: a class had <2 rows)"
            ),
            "calibration_folds": self.calibration_folds,
            "calibration_folds_effective": getattr(self, "effective_folds_", None),
            "calibration_ensemble": False,
        }


class LogisticClassifier(BaseCellTypeModel):
    name = "logistic"

    def __init__(self, *, C: float = 1.0, max_iter: int = 500, **kwargs: object):
        super().__init__(**kwargs)
        self.C = float(C)
        self.max_iter = int(max_iter)

    def fit(self, X: Matrix, y: np.ndarray, **_: object) -> "LogisticClassifier":
        self.estimator_ = LogisticRegression(
            C=self.C,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=self.max_iter,
            random_state=self.seed,
        )
        self.estimator_.fit(as_csr(X), np.asarray(y, dtype=str))
        self.classes_ = self.estimator_.classes_.astype(str)
        return self

    def predict_proba(self, X: Matrix) -> np.ndarray:
        return self.estimator_.predict_proba(as_csr(X))

    def parameters(self) -> dict[str, object]:
        return {
            **super().parameters(),
            "C": self.C,
            "max_iter": self.max_iter,
            "class_weight": "balanced",
        }
