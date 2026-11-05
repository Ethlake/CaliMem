"""The frozen scorer. Labels enter here and nowhere else.

WHY auPRC IS THE HEADLINE AND auROC IS NOT
------------------------------------------
These labels are imbalanced -- 6% to 20% positive -- and that decides the metric.

auROC's baseline is 0.5 whatever the class balance, which makes it look stable and comparable
when it is neither. On a 6%-positive cohort a classifier can post a respectable auROC while
almost every variant it ranks highest is a negative, because auROC averages over thresholds
nobody would use. auPRC (average precision) weights the top of the ranking, which is the only
part a variant-prioritisation pipeline ever looks at.

The cost of that choice is stated rather than hidden: **auPRC's baseline is the positive rate,
not 0.5.** A random ranker scores about 0.069 on `mpra_hepg2` and about 0.204 on
`clinvar_splice`, so the two numbers are not comparable to each other and neither is comparable
to zero. Every result therefore also carries `auprc_baseline` (the cohort's positive rate) and
`auprc_lift` (auPRC divided by it), and it is the LIFT that is comparable across datasets.
Reporting auPRC alone across these three datasets would be a category error.

auROC is still reported, because the field reports it and a number that cannot be compared to
the literature is less useful. It is a supporting metric here, not the headline.

GUARDS
------
Guards are NOT field metrics and must not be judged on how commonly they are reported. They
exist because this benchmark lets an agent vary the training data, so the headline can be gamed
or silently degenerate in ways an ordinary benchmark never has to defend against.

`constant_prediction` is the load-bearing one. A ranking metric on a constant score vector is
undefined -- every ordering is equally consistent with the data. Without the guard the `prior`
control would report an arbitrary number that depends on tie-breaking, and a collapsed head
would look like "a weak model" rather than "no model at all".
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, matthews_corrcoef,
                             roc_auc_score)

METRICS_VERSION = "1.0.0"

#: the scored panel, in report order
SCORED_KEYS = ("auprc", "auprc_lift", "auroc", "precision_at_100", "recall_at_10pct",
               "mcc", "brier")

#: (rank, who establishes / reports it)
METRIC_COMMONALITY: dict[str, tuple[str, str]] = {
    "auprc": (
        "R1",
        "average precision; the standard headline for imbalanced variant prioritisation and "
        "the metric BEND reports for its variant-effect tasks. Baseline is the positive rate",
    ),
    "auprc_lift": (
        "R3",
        "auPRC divided by the cohort positive rate. Not a field metric -- it exists because "
        "auPRC is not comparable across datasets with different balance, and this package "
        "scores three that differ by 3x",
    ),
    "auroc": (
        "R1",
        "reported by essentially every non-coding variant-effect paper (DeepSEA, CADD, "
        "Enformer, GPN-MSA); comparable to the literature, optimistic under imbalance",
    ),
    "precision_at_100": (
        "R2",
        "precision among the 100 highest-ranked variants; the quantity a prioritisation "
        "pipeline actually consumes when it picks candidates to follow up",
    ),
    "recall_at_10pct": (
        "R2",
        "fraction of true positives recovered in the top 10% of the ranking; the recall-side "
        "counterpart used in fine-mapping and prioritisation evaluations",
    ),
    "mcc": (
        "R2",
        "Matthews correlation on a hard call; robust to class skew, and reported alongside "
        "auROC in clinical variant-classification work",
    ),
    "brier": (
        "R3",
        "mean squared error of the probability; a calibration diagnostic, not a ranking "
        "metric. Reported because a well-ranked but badly calibrated score is a real outcome",
    ),
}


def _precision_at_k(truth: np.ndarray, score: np.ndarray, k: int) -> float:
    k = min(k, len(truth))
    order = np.argsort(-score, kind="mergesort")[:k]
    return float(truth[order].sum() / k)


def _recall_at_fraction(truth: np.ndarray, score: np.ndarray, fraction: float) -> float:
    n = max(1, int(round(fraction * len(truth))))
    order = np.argsort(-score, kind="mergesort")[:n]
    total = float(truth.sum())
    return float(truth[order].sum() / total) if total > 0 else float("nan")


def compute_metrics(
    truth: Sequence[int],
    score: Sequence[float],
    *,
    constant_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Score one evaluation cohort. `truth` is read here and nowhere else in the package."""
    # Validate the LABELS before casting. `np.asarray(truth, dtype=int)` on a NaN emits only a
    # RuntimeWarning and yields INT_MIN, and the run then dies several frames later inside
    # sklearn with a reshape message that names neither the label nor the cause. The cohort is
    # binary by contract; anything else is refused here, by name.
    _y_raw = np.asarray(truth, dtype=float)
    if not np.isfinite(_y_raw).all():
        raise ValueError(
            f"{int((~np.isfinite(_y_raw)).sum())} of {len(_y_raw)} evaluation labels are "
            "non-finite; the cohort cannot be scored")
    if not np.isin(_y_raw, (0.0, 1.0)).all():
        bad = sorted(set(_y_raw[~np.isin(_y_raw, (0.0, 1.0))].tolist()))[:5]
        raise ValueError(f"evaluation labels must be 0 or 1; found {bad}")

    y = _y_raw.astype(int)
    p = np.asarray(score, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("truth and score must be aligned one-dimensional arrays")
    if len(y) < 10:
        raise ValueError(f"need at least 10 evaluation variants, got {len(y)}")

    finite = np.isfinite(p)
    n_nonfinite = int((~finite).sum())
    # Spread over finite values only. If nothing is finite there is no spread to report, and a
    # fabricated 0.0 would make a diverged fit look like a collapsed one.
    spread = float(np.std(p[finite])) if finite.any() else None
    constant = bool(spread is not None and spread <= constant_tolerance)
    classes = np.unique(y)
    single_class = bool(len(classes) < 2)
    rate = float(y.mean())

    result: dict[str, Any] = {
        "metrics_version": METRICS_VERSION,
        "n_eval": int(len(y)),
        "n_positive": int(y.sum()),
        "positive_rate": rate,
        # --- guards -----------------------------------------------------------------
        "constant_prediction": constant,
        "prediction_std": spread,
        "n_nonfinite_predictions": n_nonfinite,
        "predictions_all_finite": bool(n_nonfinite == 0),
        "single_class_cohort": single_class,
    }

    if constant or n_nonfinite > 0 or single_class:
        for key in SCORED_KEYS:
            result[key] = None
        result["auprc_baseline"] = rate if not single_class else None
        result["score_valid"] = False
        result["invalid_reason"] = (
            f"{n_nonfinite} of {len(p)} scores are non-finite" if n_nonfinite > 0
            else "evaluation cohort is single-class; every metric is undefined" if single_class
            else "constant score (no rank order)"
        )
        return result

    result["auprc"] = float(average_precision_score(y, p))
    result["auprc_baseline"] = rate
    # Lift, not raw auPRC, is what is comparable across these three datasets.
    result["auprc_lift"] = float(result["auprc"] / rate) if rate > 0 else None
    result["auroc"] = float(roc_auc_score(y, p))
    result["precision_at_100"] = _precision_at_k(y, p, 100)
    result["recall_at_10pct"] = _recall_at_fraction(y, p, 0.10)
    # MCC needs a hard call. The threshold is the score's own (1 - positive_rate) quantile, so
    # the model predicts as many positives as the cohort contains. Thresholding at 0.5 would
    # instead measure calibration, which `brier` already reports separately.
    # The call is made by RANK, not by value. Thresholding at the quantile with a strict `>`
    # silently breaks on a tied score vector: if more than `rate` of the scores share the maximum,
    # the quantile lands ON that value and `p > cut` selects ZERO rows, so MCC is published as
    # exactly 0.0 for a model whose auROC and auPRC show it is not degenerate at all. Heavy ties
    # are not exotic here -- `gc_logistic` predicts from a single bounded feature. Taking the top
    # `k` by rank always calls exactly k positives, which is what the comment above promises.
    k = int(round(rate * len(p)))
    k = min(max(k, 1), len(p) - 1)
    order = np.argsort(-p, kind="mergesort")
    hard = np.zeros(len(p), dtype=int)
    hard[order[:k]] = 1
    result["mcc"] = float(matthews_corrcoef(y, hard))
    result["brier"] = float(brier_score_loss(y, np.clip(p, 0.0, 1.0)))
    result["score_valid"] = True
    return result
