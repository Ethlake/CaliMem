"""Baseline perturbation-prediction models + task wiring (see base.py, linear_additive.py).

The trivial baselines (LinearAdditive / Mean*) are CPU/NumPy and import eagerly. The native NN
models (CPA / LatentAdditive / SAMS-VAE / Biolord / GEARS) and torch are imported LAZILY via
__getattr__, so ``import models`` / ``from models import LinearAdditiveModel`` stays torch-free
(the linear/mean path runs in the torch-free curation-train venv); ``from models import CPANN``
triggers the torch import only when first used. The native model classes are also reachable by
their submodule path (``models.cpa_nn.CPANN``), which is how ``model.pkl`` unpickles at eval.
(The retired cell-gears + PerturBench-subprocess wrappers now live under _retired_perturbench/.)
"""
from .base import PerturbationModel, PerturbationTask, parse_combo
from .linear_additive import LinearAdditiveModel, MeanBaseline, MeanAcrossTrainingBaseline

_LAZY = {
    "NNPerturbationModel": "nn_common", "PerturbationFeaturizer": "nn_common",
    "CPANN": "cpa_nn", "LatentAdditiveNN": "latent_additive_nn",
    "SAMSVAENN": "sams_vae_nn", "BiolordNN": "biolord_nn", "GEARSNN": "gears_nn",
}


def __getattr__(name):                          # PEP 562 lazy attribute access (defers the torch import)
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["PerturbationModel", "PerturbationTask", "parse_combo",
           "LinearAdditiveModel", "MeanBaseline", "MeanAcrossTrainingBaseline",
           "CPANN", "LatentAdditiveNN", "SAMSVAENN", "BiolordNN", "GEARSNN"]
