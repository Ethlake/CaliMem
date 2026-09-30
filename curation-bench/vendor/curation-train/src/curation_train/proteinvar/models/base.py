"""The frozen model contract for supervised variant-effect regression.

THE TASK. Given a set of *labelled* single substitutions of one protein, predict the assay
score of *held-out* substitutions of the same protein. Under this package's frozen split the
held-out variants sit at residue positions carrying no labelled variant in training. Those
positions are INTERLEAVED with training positions rather than distant from them (mean distance to
the nearest training position is 1.0-1.02 residues; see data/DATASETS.md), so this is transfer to
an unlabelled residue between labelled ones
across the sequence, not interpolation within it.

THE LEAKAGE BOUNDARY. `VariantInput` carries the features and nothing else -- there is no
field on it that could hold an assay score. Training labels arrive as a separate argument to
`fit`, and `predict` receives only a `VariantInput`. So there is structurally nowhere for an
evaluation label to reach a model, in either direction. This is the same construction the
sibling packages use, and it is deliberate: a leakage boundary that depends on everyone
remembering not to pass something is not a boundary.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VariantInput:
    """Everything a model may see about a set of variants. Deliberately label-free."""

    variant_id: np.ndarray
    mutant: np.ndarray
    wt_aa: np.ndarray
    position: np.ndarray
    mut_aa: np.ndarray
    mutated_sequence: np.ndarray
    wildtype_sequence: str

    def __len__(self) -> int:
        return len(self.variant_id)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, wildtype_sequence: str) -> "VariantInput":
        return cls(
            variant_id=frame["variant_id"].to_numpy(str),
            mutant=frame["mutant"].to_numpy(str),
            wt_aa=frame["wt_aa"].to_numpy(str),
            position=frame["position"].to_numpy(int),
            mut_aa=frame["mut_aa"].to_numpy(str),
            mutated_sequence=frame["mutated_sequence"].to_numpy(str),
            wildtype_sequence=wildtype_sequence,
        )


class VariantEffectModel(ABC):
    """fit(reference variants, their scores) -> predict(query variants)."""

    #: registry key; set by each subclass
    name: str = "base"
    #: one-line description of the decision mechanism, reported in `parameters()`
    mechanism: str = ""
    #: does this model consume a pretrained protein language model?
    uses_plm: bool = False

    def __init__(self, *, seed: int = 0, **_: Any) -> None:
        self.seed = int(seed)
        self.fitted_ = False

    @abstractmethod
    def fit(self, variants: VariantInput, scores: np.ndarray) -> "VariantEffectModel":
        ...

    @abstractmethod
    def predict(self, variants: VariantInput) -> np.ndarray:
        ...

    def _require_fitted(self) -> None:
        if not getattr(self, "fitted_", False):
            raise RuntimeError(f"{self.name}: predict() called before fit()")

    def parameters(self) -> dict[str, Any]:
        return {"model": self.name, "mechanism": self.mechanism,
                "uses_plm": bool(self.uses_plm), "seed": self.seed}
