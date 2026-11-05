"""The control and the non-PLM linear baseline.

WHY THERE IS NO POSITION-INDEXED MODEL IN THE ROSTER
-----------------------------------------------------
The obvious non-PLM baseline for variant effect is ridge on a position x amino-acid one-hot,
and ProteinGym's supervised benchmark reports exactly that. It is **not shipped here**,
because under this package's frozen split it cannot produce a score at all.

In a single-mutant DMS assay each (position, amino-acid) pair occurs exactly once. This
package's split is position-disjoint, so every evaluation variant sits at a residue the
training set never covered, and its one-hot feature vector is therefore all zeros. A ridge
head returns its intercept for all of them: the prediction is a literal constant, every rank
statistic is undefined, and the scorer's `constant_prediction` guard reports `null`. This was
measured on all four datasets before the model was cut -- it is a structural property of the
split, not a tuning failure, and no value of alpha changes it.

(A 5-fold cross-validated version does produce small non-zero numbers, roughly 0.00 to -0.09.
Those are an artifact of pooling folds -- each fold contributes a different intercept, and the
step between intercepts creates a rank order out of nothing. That is worth knowing if you
compare against published CV numbers.)

`aa_property_ridge` replaces it: the same linear, non-PLM idea, on features that are
*position-independent* and therefore transfer to unseen residues.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ._features import substitution_features
from .base import VariantEffectModel, VariantInput


class MeanPredictor(VariantEffectModel):
    """Non-informative control: predicts the training mean for every variant.

    It exists so a curation "gain" can be checked against the score achievable while learning
    nothing from the sequence at all. Its rank statistics are undefined by construction -- a
    constant prediction has no rank order -- so the scorer reports `null` with
    `constant_prediction: true` rather than a number. That is the point: the control makes the
    degenerate case visible instead of letting it masquerade as a low score, and it is the
    reference against which a collapsed trained model is recognised as collapsed.
    """

    name = "mean"
    mechanism = "training-mean constant"

    def fit(self, variants: VariantInput, scores: np.ndarray) -> "MeanPredictor":
        self.value_ = float(np.mean(scores))
        self.fitted_ = True
        return self

    def predict(self, variants: VariantInput) -> np.ndarray:
        self._require_fitted()
        return np.full(len(variants), self.value_, dtype=np.float64)

    def parameters(self) -> dict:
        return {**super().parameters(), "fitted_mean": getattr(self, "value_", None)}


class AAPropertyRidge(VariantEffectModel):
    """Ridge on position-independent substitution features. The non-PLM linear baseline.

    Features, all of which transfer to residues never seen in training:

      * one-hot of the wild-type amino acid and of the substituted amino acid (40 dims);
      * the BLOSUM62 exchangeability score of the pair -- how often evolution accepts this
        substitution (Henikoff & Henikoff, *PNAS* 89:10915-10919, 1992);
      * deltas in five physicochemical scales between wild-type and substituted residue
        (hydropathy, volume, charge, polarity, helix propensity);
      * relative position along the sequence, which carries coarse structural context
        (termini behave differently from the core) without indexing an exact residue.

    Nothing here is keyed to an absolute position, which is exactly what lets it extrapolate
    where a one-hot cannot. It is the honest floor for "what can a linear model do without a
    protein language model", and it is genuinely hard to beat on the smaller assays.
    """

    name = "aa_property_ridge"
    mechanism = "ridge on BLOSUM62 + physicochemical substitution features"

    def __init__(self, *, alpha: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)

    def fit(self, variants: VariantInput, scores: np.ndarray) -> "AAPropertyRidge":
        X = substitution_features(variants)
        self.n_features_ = int(X.shape[1])
        # Standardize on TRAINING rows and reuse those statistics at predict time; fitting the
        # scaler on the query would leak query statistics into its own prediction.
        self.scaler_ = StandardScaler().fit(X)
        self.estimator_ = Ridge(alpha=self.alpha).fit(
            self.scaler_.transform(X), np.asarray(scores, dtype=float)
        )
        self.fitted_ = True
        return self

    def predict(self, variants: VariantInput) -> np.ndarray:
        self._require_fitted()
        X = self.scaler_.transform(substitution_features(variants))
        return self.estimator_.predict(X).astype(np.float64)

    def parameters(self) -> dict:
        return {**super().parameters(), "alpha": self.alpha,
                "n_features": getattr(self, "n_features_", None)}
