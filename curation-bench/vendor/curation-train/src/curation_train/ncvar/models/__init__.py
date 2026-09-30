"""Frozen baseline registry for non-coding variant effect classification.

Five models: a control, a confounder probe, a composition baseline, and two deep models.

    prior             control        -- training positive-rate constant; learns nothing
    gc_logistic       probe          -- logistic on GC fraction ALONE (one feature)
    kmer_logistic     composition    -- logistic on canonical 4-mer frequencies
    seq_cnn           neural         -- 1D CNN over the one-hot window (DeepSEA/Basset family)
    dnabert_logistic  neural (PLM)   -- logistic head on frozen DNABERT-6 embeddings

WHY THESE FIVE
--------------
Selection rule is **field adoption**, with one addition specific to this task.

`seq_cnn` is the convolutional regulatory-sequence classifier DeepSEA and Basset established
for exactly this input. `dnabert_logistic` is the frozen-DNA-language-model probe BEND uses to
compare DNA LMs, on DNABERT -- one of the models BEND compares. `kmer_logistic` is the
gapped-k-mer/gkm-SVM family in its simplest form, the standard non-neural comparator for
regulatory sequence. All three are named in this task's scorecard entry or in the benchmark it
inherits from.

`gc_logistic` is the addition, and it is not a competitor. The scorecard's central warning for
this task is that positive/negative matching is make-or-break: "decoys must be matched on MAF,
LD, distance-to-TSS, and GC or the classifier learns confounders." A model that sees *only* GC
content turns that warning into a number: how much of a dataset is reachable through one
confounder, and therefore how much of a richer model's score might be the same shortcut.

It is a DATASET diagnostic, not a curation-sensitive one. Measured: with a single feature the
score is monotone in GC, so every ranking metric depends only on the sign of the coefficient --
across five extreme curations it took exactly two distinct auPRC values. See `models/README.md`.

DEEP-LEARNING COVERAGE
----------------------
Two of the five are neural and both are field-benchmarked families: `seq_cnn` (DeepSEA/Basset)
and `dnabert_logistic` (BEND/DNABERT). The DNABERT checkpoint is FROZEN and never fine-tuned,
so an agent's curation moves the head and nothing else.

WHY NO ENFORMER/BORZOI/CADD
---------------------------
They are the state of the art and they are deliberately absent. Enformer and Borzoi are track
models scored through ref/alt deltas: shipping one would put multiple gigabytes of frozen
predictor upstream of the only thing a curation can move, so most of the pipeline would sit
outside the benchmark. CADD is trained on a proxy label (derived vs simulated variants) whose
relationship to these three labels is exactly the circularity the scorecard warns about.
`models/README.md` states both reasons next to the leaderboard.
"""
from __future__ import annotations

from typing import Any

from .base import VariantEffectClassifier, VariantInput
from .baselines import GCLogistic, KmerLogistic, PriorPredictor
from .neural import DNABertLogistic, SequenceCNN

MODEL_REGISTRY: dict[str, type[VariantEffectClassifier]] = {
    "prior": PriorPredictor,
    "gc_logistic": GCLogistic,
    "kmer_logistic": KmerLogistic,
    "seq_cnn": SequenceCNN,
    "dnabert_logistic": DNABertLogistic,
}

#: torch-backed models. They share one device policy -- CPU is the frozen, cross-machine
#: comparable recipe and `--device cuda` is an opt-in that marks a run device-specific -- and
#: one determinism contract.
NEURAL: tuple[str, ...] = ("seq_cnn", "dnabert_logistic")

#: Models that consume a pretrained DNA language model.
PLM_BASED: tuple[str, ...] = ("dnabert_logistic",)

#: Models that are diagnostics rather than curation targets. A "gain" on one of these is
#: evidence about the dataset's construction, not about the curation's quality.
DIAGNOSTIC: tuple[str, ...] = ("prior", "gc_logistic")

#: Published method each baseline reimplements, and the evidence for its adoption.
PROVENANCE: dict[str, tuple[str, str]] = {
    "prior": (
        "class-prior constant",
        "the non-informative floor every real model must beat",
    ),
    "gc_logistic": (
        "single-feature GC classifier",
        "not a published method -- an instrument for the scorecard's stated hazard that "
        "unmatched decoys let a classifier learn base composition instead of function",
    ),
    "kmer_logistic": (
        "k-mer composition + linear classifier, the gkm-SVM family reduced to its simplest "
        "form (Ghandi et al., PLoS Comput Biol 10:e1003711, 2014)",
        "the standard non-neural comparator for regulatory sequence classification",
    ),
    "seq_cnn": (
        "1D CNN over a one-hot genomic window -- Zhou & Troyanskaya, DeepSEA, Nature Methods "
        "12:931-934, 2015; Kelley et al., Basset, Genome Research 26:990-999, 2016",
        "the architecture that established sequence-based non-coding variant scoring",
    ),
    "dnabert_logistic": (
        "frozen DNA language model embeddings + linear head -- Ji et al., DNABERT, "
        "Bioinformatics 37:2112-2120, 2021; protocol from Marin et al., BEND, 2023",
        "BEND's supervised protocol for comparing DNA language models, on a model it compares",
    ),
}


def make_model(name: str, *, seed: int = 0, **kwargs: Any) -> VariantEffectClassifier:
    try:
        cls = MODEL_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}") from exc
    return cls(seed=seed, **kwargs)


__all__ = [
    "DIAGNOSTIC", "DNABertLogistic", "GCLogistic", "KmerLogistic", "MODEL_REGISTRY", "NEURAL",
    "PLM_BASED", "PROVENANCE", "PriorPredictor", "SequenceCNN", "VariantEffectClassifier",
    "VariantInput", "make_model",
]
