"""Frozen integration-model registry.

Five models: a negative control, two classical correctors, and two neural correctors.

    pca      unintegrated control   -- reference PCA basis, no correction
    combat   feature space          -- per-batch location/scale adjustment before PCA
    harmony  cluster geometry       -- diversity-penalised soft k-means + ridge correction
    cvae     neural, generative     -- conditional VAE; batch is a decoder covariate
    mmd      neural, distributional -- autoencoder + maximum-mean-discrepancy penalty

Every model implements the inductive contract in `base.py`: `fit(reference)` on curated
training cells, `transform(query)` on held-out cells.

WHY THESE FIVE
--------------
The selection rule is **field adoption**, not our own preference: every corrector here is
a member of the roster benchmarked by scIB (Luecken et al., *Nat Methods* 19:41-50, 2022),
which is the reference benchmark this task's data and metrics come from. `cvae` is the scVI
formulation and `mmd` is the SAUCIE formulation; both are scIB members and both are neural,
which satisfies the requirement that at least two frozen baselines be deep-learning methods
that the field actually benchmarks.

Three models were removed from an earlier eight-model roster. The reasons are recorded here
because "we shipped fewer models" is otherwise indistinguishable from "we could not get them
to work", and both removals below were measured:

    mnn    Haghverdi et al. 2018; a genuine scIB member and a defensible keep. Dropped only
           because the roster caps at five and `combat` covers the classical slot with a
           tighter null-curation band on all three atlases (0.0048/0.0075/0.0035 versus
           mnn's 0.0107/0.0108/0.0098). This is a roster-size decision, not a quality
           judgement against MNN.
    inmf   LIGER (Welch et al. 2019). Removed on MEASURED INSTRUMENT QUALITY: its
           null-curation band is 0.1001 on pancreas, 0.0570 on lung, 0.0296 on immune --
           an order of magnitude worse than every other model, and wider than any curation
           effect measured on this package. A model whose noise floor exceeds the signal
           cannot be used to score a curation.
    dann   Adversarial (gradient-reversal) batch removal. Its bands are fine
           (0.0095/0.0068/0.0096). Removed on ADOPTION: unlike scVI and SAUCIE, no
           gradient-reversal integrator is a standard member of the single-cell integration
           benchmarks, so it does not qualify as "commonly benchmarked in the field".

The two neural integrators differ in WHERE the batch correction comes from, which matters
for a curation benchmark: `cvae` removes batch largely by architecture (batch is handed to
the decoder), while `mmd` only removes as much as it can learn from the reference cells it
was given -- so `mmd` is the more curation-sensitive of the two.
"""

from .base import IntegrationInput, IntegrationModel, IntegrationResult
from .combat import CombatPCA
from .harmony import Harmony
from .neural import ConditionalVAE, MMDAutoencoder
from .pca import UnintegratedPCA

MODELS = {
    "pca": UnintegratedPCA,
    "combat": CombatPCA,
    "harmony": Harmony,
    "cvae": ConditionalVAE,
    "mmd": MMDAutoencoder,
}

#: Models implemented as neural networks. They accept `device=` and are the only models
#: whose numbers are device-specific; the frozen recipe pins CPU.
NEURAL = ("cvae", "mmd")

#: Models that perform an actual batch correction. `pca` is a negative control and must
#: never be used as the uncurated reference for a corrected model's score.
CORRECTORS = ("combat", "harmony", "cvae", "mmd")

#: Published method each frozen baseline reimplements, and the benchmark that establishes
#: its adoption. Consumed by `models/README.md` and the docs so the roster's justification
#: cannot drift away from the registry.
PROVENANCE = {
    "pca": ("unintegrated control", "no correction; the floor every corrector must beat"),
    "combat": (
        "ComBat -- Johnson, Li & Rabinovic, Biostatistics 8:118-127, 2007",
        "scIB roster member; the most widely used location/scale batch correction",
    ),
    "harmony": (
        "Harmony -- Korsunsky et al., Nat Methods 16:1289-1296, 2019",
        "scIB roster member and its top-ranked non-deep method",
    ),
    "cvae": (
        "scVI -- Lopez et al., Nat Methods 15:1053-1058, 2018",
        "scIB roster member; the most benchmarked deep integration method",
    ),
    "mmd": (
        "SAUCIE -- Amodio et al., Nat Methods 16:1139-1145, 2019",
        "scIB roster member; the reference MMD-based deep integrator",
    ),
}


def make_model(name: str, **kwargs) -> IntegrationModel:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODELS)}")
    return MODELS[name](**kwargs)


__all__ = [
    "CORRECTORS",
    "NEURAL",
    "PROVENANCE",
    "IntegrationInput",
    "IntegrationModel",
    "IntegrationResult",
    "MODELS",
    "make_model",
]
