"""The control, the confounder probe, and the non-neural sequence baseline.

The middle one is specific to this task and is the reason to read this file.

WHY A GC-ONLY MODEL IS IN THE ROSTER
------------------------------------
The central methodological hazard in non-coding variant benchmarks is that positives and
negatives are assembled from different places, so they differ in ways that have nothing to do
with function. GC content is the classic one: regulatory elements are GC-rich, so if the
positive set is drawn from promoters and the negative set from anywhere, a model can score well
by measuring GC and never learning anything about variant effect at all.

`gc_logistic` sees **one feature**: the GC fraction of the window. It cannot represent a motif,
a position, or an allele. Whatever it scores is how much of a dataset is reachable through that
single confounder, which is the ceiling on how much of any richer model's score might be the
same shortcut rather than biology.

WHAT IT DOES NOT DO, MEASURED. It is not a detector for whether a *curation* injected GC signal.
With one feature the score is a monotone function of GC, so the ranking -- and therefore every
ranking metric -- depends only on the SIGN of the fitted coefficient, not on its value. Across
five deliberately extreme curations of `clinvar_splice` (full train, a random half, a
positive-enriched set at 66.7% positive, and the low-GC and high-GC halves) it took exactly TWO
distinct auPRC values: 0.265043 whenever the coefficient came out negative and 0.169756 when the
high-GC-only curation flipped it positive. Curation moves it in one bit or not at all.

So read it as a DATASET diagnostic: a fixed property of the evaluation cohort, telling you how
confounded that cohort is. On `clinvar_splice` it reaches auPRC 0.265 against a 0.204 baseline --
lift 1.31 from base composition alone, before any model has looked at a motif.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ._features import kmer_counts
from .base import VariantEffectClassifier, VariantInput


class PriorPredictor(VariantEffectClassifier):
    """Non-informative control: returns the training positive rate for every variant.

    It exists so a curation "gain" can be checked against the score achievable while learning
    nothing from sequence at all. Its ranking statistics are undefined by construction -- a
    constant score has no rank order -- so the scorer reports `null` with
    `constant_prediction: true` rather than a number. That is the point: the control makes the
    degenerate case visible instead of letting it masquerade as a low score, and it is the
    reference against which a collapsed trained model is recognised as collapsed.
    """

    name = "prior"
    mechanism = "training positive-rate constant"

    def fit(self, variants: VariantInput, labels: np.ndarray) -> "PriorPredictor":
        self.rate_ = float(np.mean(labels))
        self.fitted_ = True
        return self

    def predict_proba(self, variants: VariantInput) -> np.ndarray:
        self._require_fitted()
        return np.full(len(variants), self.rate_, dtype=np.float64)

    def parameters(self) -> dict:
        return {**super().parameters(), "fitted_positive_rate": getattr(self, "rate_", None)}


class GCLogistic(VariantEffectClassifier):
    """Logistic regression on GC content ALONE. A confounder probe, not a competitor.

    One feature. If this scores well above chance on a dataset, that dataset's positives and
    negatives differ in base composition, and any model with access to sequence can exploit the
    same difference without learning biology. See the module docstring.
    """

    name = "gc_logistic"
    mechanism = "logistic regression on window GC fraction (single feature)"

    def __init__(self, *, C: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.C = float(C)

    def fit(self, variants: VariantInput, labels: np.ndarray) -> "GCLogistic":
        X = np.asarray(variants.gc_content, dtype=float).reshape(-1, 1)
        self.scaler_ = StandardScaler().fit(X)
        self.estimator_ = LogisticRegression(C=self.C, max_iter=1000).fit(
            self.scaler_.transform(X), np.asarray(labels, dtype=int)
        )
        self.fitted_ = True
        return self

    def predict_proba(self, variants: VariantInput) -> np.ndarray:
        self._require_fitted()
        X = np.asarray(variants.gc_content, dtype=float).reshape(-1, 1)
        return self.estimator_.predict_proba(self.scaler_.transform(X))[:, 1].astype(np.float64)

    def parameters(self) -> dict:
        return {**super().parameters(), "C": self.C, "n_features": 1}


class KmerLogistic(VariantEffectClassifier):
    """Logistic regression on k-mer composition of the window. The non-neural sequence baseline.

    This is the gapped-k-mer / gkm-SVM family of regulatory-sequence classifiers reduced to its
    simplest form: count every k-mer in the window, regress the label on those counts. It has no
    notion of position and no notion of which allele changed, so it is a *composition* model --
    which makes it the right comparator for asking how much of a dataset is explained by
    composition alone, one level up from `gc_logistic`'s single feature.

    k=4 gives 136 features after reverse-complement collapsing, which is estimable from ~11,000
    training rows. k=6 would give 2,080 and start to overfit at this sample size.
    """

    name = "kmer_logistic"
    mechanism = "logistic regression on reverse-complement-collapsed k-mer counts"

    def __init__(self, *, k: int = 4, C: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.k = int(k)
        self.C = float(C)

    def fit(self, variants: VariantInput, labels: np.ndarray) -> "KmerLogistic":
        X = kmer_counts(variants.sequence, self.k)
        self.n_features_ = int(X.shape[1])
        # Standardize on the TRAINING rows and reuse those statistics at predict time; fitting
        # the scaler on the query would leak query statistics into its own prediction.
        self.scaler_ = StandardScaler().fit(X)
        self.estimator_ = LogisticRegression(C=self.C, max_iter=2000).fit(
            self.scaler_.transform(X), np.asarray(labels, dtype=int)
        )
        self.fitted_ = True
        return self

    def predict_proba(self, variants: VariantInput) -> np.ndarray:
        self._require_fitted()
        X = self.scaler_.transform(kmer_counts(variants.sequence, self.k))
        return self.estimator_.predict_proba(X)[:, 1].astype(np.float64)

    def parameters(self) -> dict:
        return {**super().parameters(), "k": self.k, "C": self.C,
                "n_features": getattr(self, "n_features_", None)}
