"""Label-blind data structures shared by every frozen integration model.

**The evaluation contract is inductive reference mapping.** A model is fit on the curated
training cells alone (the *reference*), and the evaluation cells (the *query*) are then
projected through the fitted map. Cell-type labels never cross this API in either
direction.

This is deliberate and it is what makes the benchmark measure curation. Under the
alternative transductive contract -- fitting the integrator on
``[curated_train ; evaluation]`` jointly, as Harmony and MNN are usually *published* --
the evaluation cells shape their own embedding, training cells act as dilution, and the
highest-scoring legal action available to a curation agent is deleting almost all of the
training data. That was measured on this package's own pancreas dataset: shrinking the
training set from 11,474 cells to the 46 the validator then permitted moved
``overall_score`` from 0.514 to 0.572, the largest single effect of any curation tried.
Fitting on the reference only inverts that incentive: the reference *is* the model, so
destroying it destroys the score.

Reference mapping is itself standard practice -- it is the query-to-reference setting of
Symphony (Kang et al., *Nat Commun* 2021) and scArches (Lotfollahi et al., *Nat
Biotechnol* 2022). The transductive path remains available as an explicitly-labelled
diagnostic (:meth:`IntegrationModel.fit_transform`), but it is not the scored contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class IntegrationInput:
    """The complete information exposed to a model: expression and batch only."""

    X: np.ndarray | sparse.spmatrix
    batch: np.ndarray
    obs_names: np.ndarray
    var_names: np.ndarray

    def __post_init__(self) -> None:
        if self.X.ndim != 2:
            raise ValueError("X must be two-dimensional")
        if self.X.shape[0] != len(self.batch) or self.X.shape[0] != len(self.obs_names):
            raise ValueError("X, batch, and obs_names are not aligned")
        if self.X.shape[1] != len(self.var_names):
            raise ValueError("X and var_names are not aligned")
        if len(np.unique(self.obs_names.astype(str))) != len(self.obs_names):
            raise ValueError("obs_names must be unique")
        values = self.X.data if sparse.issparse(self.X) else np.asarray(self.X)
        if not np.isfinite(values).all():
            raise ValueError("X contains nonfinite values")


@dataclass(frozen=True)
class IntegrationResult:
    embedding: np.ndarray
    metadata: dict = field(default_factory=dict)
    obs_names: np.ndarray | None = None

    def validate(self, n_obs: int, expected_obs_names: np.ndarray | None = None) -> "IntegrationResult":
        value = np.asarray(self.embedding)
        if value.ndim != 2 or value.shape[0] != n_obs:
            raise ValueError(f"embedding shape {value.shape} is not ({n_obs}, n_components)")
        if value.shape[1] < 2:
            raise ValueError("embedding must have at least two dimensions")
        if not np.isfinite(value).all():
            raise ValueError("embedding contains nonfinite values")
        if self.obs_names is None or len(self.obs_names) != n_obs:
            raise ValueError("result must carry every input obs_name")
        if expected_obs_names is not None and not np.array_equal(
            np.asarray(self.obs_names).astype(str), np.asarray(expected_obs_names).astype(str)
        ):
            raise ValueError("result obs_names/order differ from model input")
        return self


class IntegrationModel(ABC):
    """Frozen model interface. Cell-type labels cannot be passed through this API.

    Subclasses implement:

    ``fit(reference)``      learn the integration map from curated training cells only.
    ``transform(query)``    apply that fitted map to held-out cells, out of sample.

    ``fit_transform`` is provided for the transductive diagnostic path and for models
    used as a within-reference control; it is not the scored contract.
    """

    key: str

    def __init__(self, *, n_components: int = 50, seed: int = 0) -> None:
        self.n_components = int(n_components)
        self.seed = int(seed)
        if self.n_components < 2:
            raise ValueError("n_components must be at least two")
        self.fitted_ = False

    @abstractmethod
    def fit(self, reference: IntegrationInput) -> "IntegrationModel":
        raise NotImplementedError

    @abstractmethod
    def transform(self, query: IntegrationInput) -> IntegrationResult:
        raise NotImplementedError

    def fit_transform(self, data: IntegrationInput) -> IntegrationResult:
        """Transductive convenience path: fit and project the same cells.

        Used for the reference-internal embedding and for the explicitly-labelled
        ``--mode transductive`` diagnostic. Never the scored contract -- see the module
        docstring for why.
        """
        return self.fit(data).transform(data)

    def _require_fitted(self) -> None:
        if not getattr(self, "fitted_", False):
            raise RuntimeError(f"{type(self).__name__}.transform called before fit")

    def _base_metadata(self) -> dict:
        return {
            "model": self.key,
            "seed": self.seed,
            "n_components": self.n_components,
            "contract": "inductive reference mapping (fit on reference, project query)",
        }
