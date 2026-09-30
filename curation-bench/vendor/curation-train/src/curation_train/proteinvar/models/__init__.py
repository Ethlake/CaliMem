"""Frozen baseline registry for supervised protein variant-effect regression.

Five models: a negative control, a non-PLM linear baseline, and three neural models.

    mean               control        -- training-mean constant; learns nothing from sequence
    aa_property_ridge  linear         -- ridge on BLOSUM62 + physicochemical substitution features
    seq_cnn            neural         -- 1D CNN over the mutated sequence, trained from scratch
    esm2_ridge         neural (PLM)   -- ridge on frozen ESM-2 embeddings
    esm2_mlp           neural (PLM)   -- MLP head on frozen ESM-2 embeddings

WHY THESE FIVE
--------------
Selection rule is **field adoption**. `esm2_ridge` and `esm2_mlp` are the "embeddings + head"
family that ProteinGym's own supervised benchmark is built on (Notin et al., NeurIPS 2023),
with ESM-2 standing in for the MSA-Transformer / ESM-1v / Tranception encoders they compare;
`seq_cnn` is the CNN baseline from FLIP (Dallago et al., NeurIPS 2021 D&B). Both benchmarks
are named in this task's scorecard entry. `aa_property_ridge` is the non-PLM linear comparator
-- the same role ProteinGym's one-hot ridge plays there, on a featurization that survives this
package's split (see below).

WHY THE NON-PLM BASELINE IS NOT A ONE-HOT RIDGE
------------------------------------------------
ProteinGym reports ridge on a position x amino-acid one-hot as its non-PLM baseline, and that
is the model a reader will expect here. It is **not shipped**, because under this package's
frozen split it cannot produce a score at all.

In a single-mutant DMS assay each (position, amino-acid) pair occurs exactly once, and this
package's split is position-disjoint. So every evaluation variant sits at a residue absent
from training, its one-hot vector is all zeros, and the ridge head returns its intercept for
every row. The prediction is a literal constant: rank statistics are undefined, and the
scorer's `constant_prediction` guard reports `null` rather than inventing a near-zero
correlation. Measured on all four datasets, at every alpha tried. It is a structural property
of the split, not a tuning failure.

Shipping a model that returns `null` on every dataset would put a permanently uninformative
instrument in a roster of five. `aa_property_ridge` keeps the role -- linear, no language
model, cheap -- on features that are position-*independent* (which residue replaced which, its
BLOSUM62 exchangeability, shifts in five physicochemical scales) and therefore mean the same
thing at an unseen position. The one-hot featurizer stays available in `models/_features.py`
for anyone who wants to reproduce the finding.

DEEP-LEARNING COVERAGE
----------------------
Three of the five are neural and all three are field-benchmarked families: `seq_cnn` (FLIP),
`esm2_ridge` and `esm2_mlp` (ProteinGym supervised). The ESM-2 checkpoint is FROZEN and never
fine-tuned -- only the head is fitted on curated variants -- so an agent's curation moves the
head and nothing else.
"""
from __future__ import annotations

from typing import Any

from .base import VariantEffectModel, VariantInput
from .baselines import AAPropertyRidge, MeanPredictor
from .cnn import SequenceCNN
from .esm import ESM2MLP, ESM2Ridge

# `mean` predicts the training mean for every variant. It has no rank order, so every
# headline statistic here is undefined on it -- but that made it non-comparable only by
# accident of its metric, not by rule. Naming it a diagnostic, as the four sibling packages
# do for their controls, makes the exclusion a stated property instead of a side effect.
DIAGNOSTIC: tuple[str, ...] = ("mean",)

MODEL_REGISTRY: dict[str, type[VariantEffectModel]] = {
    "mean": MeanPredictor,
    "aa_property_ridge": AAPropertyRidge,
    "seq_cnn": SequenceCNN,
    "esm2_ridge": ESM2Ridge,
    "esm2_mlp": ESM2MLP,
}

#: torch-backed models, in registry order. They share one device policy -- CPU is the frozen,
#: cross-machine-comparable recipe and `--device cuda` is an opt-in that marks a run
#: device-specific -- and one determinism contract.
NEURAL: tuple[str, ...] = ("seq_cnn", "esm2_ridge", "esm2_mlp")

#: Models that consume a pretrained protein language model.
PLM_BASED: tuple[str, ...] = ("esm2_ridge", "esm2_mlp")

#: Featurizations that cannot generalise across unseen residue positions, by construction. No
#: shipped model uses one; the name is kept so tests can assert the roster stays clear of them.
POSITION_INDEXED: tuple[str, ...] = ()

#: Published method each baseline reimplements, and the benchmark establishing its adoption.
PROVENANCE: dict[str, tuple[str, str]] = {
    "mean": (
        "training-mean constant",
        "the non-informative floor every real model must beat",
    ),
    "aa_property_ridge": (
        "ridge on substitution chemistry -- BLOSUM62 (Henikoff & Henikoff, PNAS 89:10915, "
        "1992) with Kyte-Doolittle, Grantham, Zamyatnin and Pace-Scholtz residue scales",
        "the non-PLM linear comparator; fills the role ProteinGym's one-hot ridge plays, on "
        "features that survive a position-disjoint split",
    ),
    "seq_cnn": (
        "1D CNN over sequence -- Dallago et al., FLIP, NeurIPS 2021 Datasets & Benchmarks",
        "FLIP's standard from-scratch baseline for protein fitness regression",
    ),
    "esm2_ridge": (
        "frozen PLM embeddings + ridge -- Notin et al., ProteinNPT, NeurIPS 2023; "
        "ESM-2 from Lin et al., Science 379:1123-1130, 2023",
        "the core supervised baseline of the ProteinGym benchmark this package inherits",
    ),
    "esm2_mlp": (
        "frozen PLM embeddings + trained non-linear head -- same family, deep head",
        "ProteinGym supervised benchmark; the closest feasible analogue of its trained heads",
    ),
}


def make_model(name: str, *, seed: int = 0, **kwargs: Any) -> VariantEffectModel:
    try:
        cls = MODEL_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}") from exc
    return cls(seed=seed, **kwargs)


__all__ = [
    "DIAGNOSTIC",
    "AAPropertyRidge", "ESM2MLP", "ESM2Ridge", "MODEL_REGISTRY", "NEURAL", "PLM_BASED",
    "POSITION_INDEXED", "PROVENANCE", "MeanPredictor", "SequenceCNN", "VariantEffectModel",
    "VariantInput", "make_model",
]
