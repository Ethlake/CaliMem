"""The frozen model contract for non-coding variant effect classification.

THE TASK. Given labelled non-coding variants with their 501 bp of genomic context, predict
whether a held-out variant has a functional effect. Held-out variants sit on chromosomes the
model has never seen, so this is generalisation across the genome, not memorisation of a locus.

THE LEAKAGE BOUNDARY. `VariantInput` carries the features and nothing else -- there is no field
on it that could hold a label. Training labels arrive as a separate argument to `fit`, and
`predict_proba` receives only a `VariantInput`. So there is structurally nowhere for an
evaluation label to reach a model, in either direction. This is the same construction the
sibling packages use, and it is deliberate: a leakage boundary that depends on everyone
remembering not to pass something is not a boundary.

`consequence` is deliberately NOT on this class, and that is a correction rather than an
oversight. It is a VEP annotation, not a measurement, and on `clinvar_splice` it is very nearly
the label: `splice_donor_variant` is 98.0% positive and `splice_acceptor_variant` 98.4%, because
that dataset is by construction restricted to splice-proximal consequences. A classifier that
predicts each validation variant's training-set positive rate for its consequence class -- no
sequence, no allele, no position -- scores auPRC lift 4.81 on `clinvar_splice`, against 1.32 for
the best shipped model and a measured random-ranker lift of 1.01. Handing that annotation to a
model would let it skip the sequence modelling this benchmark exists to score, so by the very
principle stated above it is not passed. The column remains in the parquet, where it is
documented as a curation lever and used by two of them.

WHAT A MODEL RETURNS. A score in [0, 1] per variant, higher meaning more likely functional.
Not a hard call: the headline metric is ranking-based, and thresholding is the *reader's*
decision, made once, downstream. A model that returns hard 0/1 throws away the ranking the
benchmark scores.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VariantInput:
    """Everything a model may see about a set of variants. Deliberately label-free."""

    variant_id: np.ndarray
    chromosome: np.ndarray
    position: np.ndarray
    ref: np.ndarray
    alt: np.ndarray
    sequence: np.ndarray          # 501 bp, ALT allele at the centre
    gc_content: np.ndarray

    def __len__(self) -> int:
        return len(self.variant_id)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "VariantInput":
        return cls(
            variant_id=frame["variant_id"].to_numpy(str),
            chromosome=frame["chromosome"].to_numpy(str),
            position=frame["position"].to_numpy(int),
            ref=frame["ref"].to_numpy(str),
            alt=frame["alt"].to_numpy(str),
            sequence=frame["sequence"].to_numpy(str),
            gc_content=frame["gc_content"].to_numpy(float),
        )


class VariantEffectClassifier(ABC):
    """fit(reference variants, their labels) -> predict_proba(query variants)."""

    #: registry key; set by each subclass
    name: str = "base"
    #: one-line description of the decision mechanism, reported in `parameters()`
    mechanism: str = ""
    #: does this model consume a pretrained DNA language model?
    uses_plm: bool = False

    def __init__(self, *, seed: int = 0, **_: Any) -> None:
        self.seed = int(seed)
        self.fitted_ = False

    @abstractmethod
    def fit(self, variants: VariantInput, labels: np.ndarray) -> "VariantEffectClassifier":
        ...

    @abstractmethod
    def predict_proba(self, variants: VariantInput) -> np.ndarray:
        """Score in [0, 1] per variant; higher = more likely functional."""

    def _require_fitted(self) -> None:
        if not getattr(self, "fitted_", False):
            raise RuntimeError(f"{self.name}: predict_proba() called before fit()")

    def parameters(self) -> dict[str, Any]:
        return {"model": self.name, "mechanism": self.mechanism,
                "uses_plm": bool(self.uses_plm), "seed": self.seed}
