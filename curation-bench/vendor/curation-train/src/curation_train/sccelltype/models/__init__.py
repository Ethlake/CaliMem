"""Frozen baseline catalog for single-cell cell-type annotation.

Five models: a negative control, two classical annotators, and two neural annotators.

    majority  control        -- training class prior; learns nothing from expression
    svm       linear         -- LinearSVC + 3-fold sigmoid calibration
    logistic  linear         -- multinomial logistic regression
    actinn    neural         -- 100-50-25 ReLU MLP, discriminative
    ssvae     neural         -- semi-supervised VAE with a class-indexed latent prior

WHY THESE FIVE
--------------
The selection rule is **field adoption**, not our own preference. `svm` and `actinn` are both
members of the roster benchmarked by Abdelaal et al., *Genome Biology* 20:194 (2019) -- the
reference benchmark for automatic cell identification, and the source of two of this
package's three datasets. `ssvae` is the scANVI formulation, a member of the scIB roster and
of the Open Problems label-projection task. `logistic` is the CellTypist engine (Dominguez
Conde et al., *Science* 376:eabl5197, 2022). So both deep baselines are methods the field
actually benchmarks, which is the requirement the roster is held to.

Two of the five are additionally forced by measurement rather than chosen:

    svm       Abdelaal's best-performing method overall, and the frozen default for
              `pancreas_crosstech` and `pbmc_crossprotocol`.
    logistic  the ONLY model with a usable null-curation band on `pbmc_open_set`
              (0.0328, against svm 0.1402, actinn 0.1161, knn 0.1222, scmap 0.0787).
              It is that dataset's frozen default for this reason.

Four models were removed from an earlier nine-model roster when it was capped at five. The
reasons are recorded here because "we shipped fewer models" is otherwise indistinguishable
from "we could not get them to work":

    scmap     Kiselev et al., *Nat Methods* 15:359-362 (2018); a genuine Abdelaal roster
              member and the closest call of the four. Dropped because both classical slots
              were forced (above) and its band on `pbmc_open_set` is 0.0787, unusable there.
              NOTE: `scmap` was the only model that ever ABSTAINED, so retiring it also
              retires this package's abstention axis -- see `metrics/README.md`.
    centroid  the best instrument in the package by null-curation band
              (0.0074/0.0199/0.0027), but nearest-centroid is a generic baseline rather than
              a named, benchmarked method. Cut on adoption, against its measurement.
    knn       generic, and a poor instrument (0.0547/0.1222/0.0208).
    protonet  prototypical networks (Snell et al., NeurIPS 2017). A better instrument than
              `ssvae` on two of three datasets, but no prototypical-network method is a
              standard member of the cell-type annotation benchmarks. Cut on adoption.

`actinn` is kept despite being a mediocre instrument (bands 0.0453/0.1161/0.0415, wider than
its own best measured curation gain on `pbmc_open_set`) because it is one of only two deep
annotators here that the field benchmarks. Treat it as a transfer check, not a primary
instrument; `agent_docs/task_reference.md` says so too.
"""
from __future__ import annotations

from typing import Any

from .actinn import ACTINNClassifier
from .base import BaseCellTypeModel, Prediction
from .linear import LinearSVMClassifier, LogisticClassifier
from .majority import MajorityClassifier
from .neural import SemiSupervisedVAEClassifier


MODEL_REGISTRY = {
    "majority": MajorityClassifier,
    "svm": LinearSVMClassifier,
    "logistic": LogisticClassifier,
    "actinn": ACTINNClassifier,
    "ssvae": SemiSupervisedVAEClassifier,
}

#: The torch-backed models, in registry order.
#:
#: They share one device policy -- CPU is the frozen, cross-machine-comparable recipe and
#: `device="cuda"` is an explicit opt-in that marks a run device-specific -- and one
#: determinism contract, so anything that sweeps "the neural baselines" should read this
#: tuple rather than hard-coding names. Each brings a different inductive bias: `actinn` is
#: discriminative, `ssvae` is a semi-supervised generative model with a class-indexed latent
#: prior, so it responds to a curation through the likelihood as well as the classifier.
NEURAL: tuple[str, ...] = ("actinn", "ssvae")

#: Published method each frozen baseline reimplements, and the benchmark that establishes
#: its adoption. Consumed by `models/README.md` and the docs so the roster's justification
#: cannot drift away from the registry.
PROVENANCE: dict[str, tuple[str, str]] = {
    "majority": (
        "class-prior control",
        "the non-informative floor every real annotator must beat",
    ),
    "svm": (
        "SVM -- as benchmarked by Abdelaal et al., Genome Biology 20:194, 2019",
        "Abdelaal roster member and its best-performing method overall",
    ),
    "logistic": (
        "multinomial logistic regression -- the CellTypist engine, Dominguez Conde et al., "
        "Science 376:eabl5197, 2022",
        "the most widely deployed linear annotator in current atlas pipelines",
    ),
    "actinn": (
        "ACTINN -- Ma & Pellegrini, Bioinformatics 36:533-538, 2020",
        "Abdelaal roster member; a standard deep annotation baseline",
    ),
    "ssvae": (
        "scANVI -- Xu et al., Molecular Systems Biology 17:e9620, 2021",
        "scIB roster member and an Open Problems label-projection baseline",
    ),
}


def make_model(name: str, *, seed: int = 0, **kwargs: Any) -> BaseCellTypeModel:
    try:
        cls = MODEL_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}") from exc
    return cls(seed=seed, **kwargs)


__all__ = [
    "ACTINNClassifier",
    "BaseCellTypeModel",
    "LinearSVMClassifier",
    "LogisticClassifier",
    "MajorityClassifier",
    "MODEL_REGISTRY",
    "NEURAL",
    "PROVENANCE",
    "Prediction",
    "SemiSupervisedVAEClassifier",
    "make_model",
]
