"""Frozen dataset registry.

The registry is intentionally small and declarative.  The runner, validator,
and documentation all consume these values so that task semantics cannot
silently drift between components.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DatasetConfig:
    """Immutable configuration for one benchmark dataset."""

    name: str
    filename: str
    task_type: str
    label_key: str = "cell_type"
    evaluation_label_key: str = "evaluation_label"
    group_key: str = "study"
    default_model: str = "svm"
    unknown_label: str = "unknown"
    rejection_threshold: float = 0.0
    minimum_coverage: float = 0.95
    development_metric: str = "macro_f1"
    headline_metric: str = "macro_f1"
    # How the fixed split relates to the group axis.  The validator asserts the
    # declared rule, which is what makes "the split is a scientific unit" a
    # checked property instead of a claim in prose:
    #   "partition"      every group lies in exactly one split;
    #   "train_holdout"  training groups are disjoint from evaluation groups,
    #                    which may themselves be shared between val and test;
    #   "within_group"   a single group is split deterministically within itself.
    group_split_rule: str = "partition"
    # Reserved: False would mark a dataset kept as a saturated pass/fail pipeline
    # check rather than a comparable curation target. EVERY dataset currently
    # shipped is a scored curation target, so nothing sets it False; the field is
    # kept because the runner and docs read it and a future roster may need it.
    scored: bool = True
    role: str = ""
    # The measured uncurated baseline, so each task's headroom is visible in the
    # package instead of having to be rediscovered by every agent. These values
    # ride along in uns['task_config'], but nothing in a build reads them, so
    # measure -> record -> rebuild converges in one pass: the score depends only
    # on X, the labels, the split, and the HVG flag.
    baseline_headline: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    @property
    def is_open_set(self) -> bool:
        return self.task_type == "open_set"


DATASETS: dict[str, DatasetConfig] = {
    "pancreas_crosstech": DatasetConfig(
        name="pancreas_crosstech",
        filename="pancreas_crosstech.h5ad",
        task_type="cross_technology",
        group_key="batch",
        group_split_rule="partition",
        scored=True,
        role=(
            "scored flagship transfer task; whole sequencing technologies are "
            "assigned to train/val/test so no donor, study, or chemistry is shared"
        ),
        baseline_headline={
            "model": "svm",
            "features": "hvg",
            "val_macro_f1": 0.8663,
            "test_macro_f1": 0.8902,
            "measured_with": "run_baseline.py, uncurated canonical train split",
        },
        description=(
            "Human pancreas annotation transferred from the Baron inDrop atlas "
            "to five further technologies from five other studies, over twelve "
            "cell types including rare stromal and immune populations."
        ),
    ),
    "pbmc_open_set": DatasetConfig(
        name="pbmc_open_set",
        filename="pbmc_open_set.h5ad",
        task_type="open_set",
        group_key="study",
        group_split_rule="within_group",
        default_model="logistic",
        rejection_threshold=0.70,
        minimum_coverage=0.50,
        development_metric="known_macro_f1",
        headline_metric="open_macro_f1",
        scored=True,
        role=(
            "scored open-set task; the publisher's own CD4+ T-cell rejection "
            "population is held out of training and scored as unknown"
        ),
        baseline_headline={
            "model": "logistic",
            "features": "hvg",
            "val_known_macro_f1": 0.7864,
            "test_open_macro_f1": 0.5802,
            "test_known_macro_f1": 0.7288,
            "test_unknown_auroc": 0.7070,
            "test_unknown_aupr": 0.7338,
            "test_unknown_prevalence": 0.5728,
            "measured_with": "run_baseline.py, uncurated canonical train split",
        },
        description=(
            "Zheng PBMC annotation with the publisher's CD4+ T-cell rejection "
            "population absent from training and scored as unknown."
        ),
    ),
    "pbmc_crossprotocol": DatasetConfig(
        name="pbmc_crossprotocol",
        filename="pbmc_crossprotocol.h5ad",
        task_type="cross_protocol",
        group_key="protocol",
        group_split_rule="partition",
        scored=True,
        role="scored cross-protocol transfer over the five labels every protocol shares",
        baseline_headline={
            "model": "svm",
            "features": "hvg",
            "val_macro_f1": 0.8369,
            "test_macro_f1": 0.8408,
            "measured_with": "run_baseline.py, uncurated canonical train split",
        },
        description=(
            "PBMC annotation across 10x v2/v3, inDrops, Drop-seq, and "
            "Seq-Well using five labels shared by every protocol."
        ),
    ),
}


def get_config(name: str) -> DatasetConfig:
    """Return a dataset configuration with a useful error on bad names."""

    try:
        return DATASETS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(DATASETS))
        raise KeyError(f"unknown dataset {name!r}; choose one of: {choices}") from exc

#: Null-curation noise band per (dataset, model), measured not assumed.
#:
#: 2 * sd of the headline across EIGHT SCIENTIFICALLY IDENTICAL curations: random
#: label-stratified 50%-retention subsets of the canonical train split, differing only by
#: RNG seed, scored on the canonical validation split with the frozen recipe.
#:
#: The estimator changed in this revision and the reason matters. v1 reported max - min over
#: FOUR seeds; the range of a 4-sample set is high-variance and grows with sample count, and
#: an independent re-measurement of the same quantity moved individual bands by 2x in BOTH
#: directions. 2 * sd over eight seeds is a consistent estimator (~95% interval for a roughly
#: normal spread). Neural models were measured on GPU: the CPU/GPU difference is ~1e-5
#: relative, three orders of magnitude below the smallest band here.
#:
#: A curation delta smaller than its band is sampling noise, not a result. Two readings that
#: matter and are not obvious:
#:   - `pbmc_open_set` is by far the noisiest instrument (912 validation cells, and its
#:     smallest class has 3). `svm` measures 0.1402 there and `actinn` 0.1161 -- both wider
#:     than any curation effect measured on this package. `logistic` (0.0328) is the only
#:     usable classical instrument, which is why it is that dataset's frozen default.
#:   - `actinn` is noisy everywhere (0.0415-0.1161) and its band EXCEEDS its own best
#:     measured curation gain. It is in the roster because it is a deep annotator the field
#:     benchmarks (Abdelaal et al. 2019), not because it is a good instrument. Treat it as a
#:     transfer check, not a primary one.
#:
#: `majority` is exactly 0.0 by construction: it predicts the training class prior, so a
#: different random subset of the same distribution yields the same prediction.
NULL_CURATION_BAND: dict[str, dict[str, float]] = {
    "pancreas_crosstech": {
        "majority": 0.0,
        "svm": 0.0184,
        "logistic": 0.0117,
        "actinn": 0.0453,
        "ssvae": 0.0425,
    },
    "pbmc_open_set": {
        "majority": 0.0,
        "svm": 0.1402,
        "logistic": 0.0328,
        "actinn": 0.1161,
        "ssvae": 0.0321,
    },
    "pbmc_crossprotocol": {
        "majority": 0.0,
        "svm": 0.0134,
        "logistic": 0.0137,
        "actinn": 0.0415,
        "ssvae": 0.0196,
    },
}
