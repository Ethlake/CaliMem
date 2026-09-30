"""Classification, rejection, and open-set metrics.

The reported panel is deliberately small. Metrics were selected on how commonly the field
reports them, and every aggregate that survived either (a) is reported by essentially every
annotation paper, or (b) reorders the models relative to the headline on the shipped data --
i.e. it carries decision-relevant information the headline does not.

Retired in this revision, with the measurement that justified each:

    macro_recall           EXACT duplicate of `balanced_accuracy` -- identical to 0.0e+00
                           on 200 random multiclass problems and on all 27 shipped runs.
    micro_f1               never reorders the models on any dataset (top-1 identical to
                           macro F1 on all three); rho 0.62/0.58/0.98.
    weighted_f1            never reorders; rho 0.58/0.75/0.98.
    matthews_correlation   never reorders; rho 0.87/0.65/0.98. Common in general ML,
                           uncommon in single-cell annotation.
    macro_precision        low adoption. This one DID carry information (rho 0.25-0.43),
                           and the loss is recorded rather than glossed: it was the
                           statistic that exposed an abstaining model buying precision with
                           coverage. Per-class precision is still reported in `per_class`.
    selective_accuracy     became an exact duplicate of `accuracy` when `scmap` left the
                           roster: it is accuracy among non-abstaining cells, and no
                           remaining model abstains.

`coverage` is retained even though it is now constant at 1.0 for the same reason -- it is
the `minimum_coverage` contract check, and a guard that never fires is the point of a guard.
See `metrics/README.md` for the full commonality ranking.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)


def _float(value: Any) -> float:
    return float(np.asarray(value).item())


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    unassigned_label: str = "unassigned",
) -> dict[str, Any]:
    """Return aggregate and per-label metrics with explicit zero handling."""

    truth = np.asarray(y_true, dtype=str)
    prediction = np.asarray(y_pred, dtype=str)
    if truth.shape != prediction.shape or truth.ndim != 1:
        raise ValueError("y_true and y_pred must be aligned one-dimensional arrays")
    if labels is None:
        # The scored label space is the GROUND-TRUTH label space, never the union with
        # predictions. Including a predicted-only label adds a zero-support class whose
        # F1 is 0 by construction, which deflates every macro statistic and breaks the
        # identity macro_recall == balanced_accuracy. This bites on the open-set
        # validation split, where `unknown` is predicted but has no true positives by
        # design (the unknown populations are test-only).
        labels = sorted(set(truth).difference({unassigned_label}))
    labels = list(map(str, labels))
    # Predicted-only labels are still reported, as a diagnostic, so a model that invents
    # classes is visible rather than silently absorbed.
    predicted_only = sorted(set(prediction).difference(set(labels)).difference({unassigned_label}))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        prediction,
        labels=labels,
        zero_division=0,
    )
    matrix_labels = sorted(set(truth).union(prediction))
    assigned = prediction != unassigned_label
    result: dict[str, Any] = {
        "n_cells": int(len(truth)),
        "accuracy": _float(accuracy_score(truth, prediction)),
        "balanced_accuracy": _float(balanced_accuracy_score(truth, prediction)),
        "macro_f1": _float(f1_score(truth, prediction, labels=labels, average="macro", zero_division=0)),
        "median_per_class_f1": _float(np.median(f1)),
        "coverage": _float(assigned.mean()),
        # --- degeneracy guard inputs -------------------------------------------------
        # `coverage` alone cannot see the failure that actually matters here: a model (or
        # a curation) that collapses onto the majority class scores high accuracy and
        # coverage 1.0 while a minority label disappears entirely. `min_per_class_recall`
        # is zero exactly when some scored label is never recovered, and the class counts
        # expose collapse directly. This is the structural analogue of the perturbation
        # task's rank/mode-collapse guard.
        "n_truth_classes": int(len(labels)),
        "n_predicted_classes": int(len(set(prediction[assigned]))),
        "min_per_class_recall": _float(np.min(recall)) if len(recall) else 0.0,
        "predicted_only_labels": predicted_only,
        "per_class": {
            label: {
                "precision": _float(precision[i]),
                "recall": _float(recall[i]),
                "f1": _float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": {
            "labels": matrix_labels,
            "values": confusion_matrix(
                truth, prediction, labels=matrix_labels
            ).astype(int).tolist(),
        },
    }
    return result


def open_set_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    known_confidence: Sequence[float],
    *,
    unknown_label: str = "unknown",
) -> dict[str, Any]:
    """Metrics that separate known-class transfer from unknown detection."""

    truth = np.asarray(y_true, dtype=str)
    prediction = np.asarray(y_pred, dtype=str)
    confidence = np.asarray(known_confidence, dtype=float)
    if not (truth.shape == prediction.shape == confidence.shape):
        raise ValueError("open-set inputs must be aligned")
    truth_unknown = truth == unknown_label
    predicted_unknown = prediction == unknown_label
    detection_truth = truth_unknown.astype(int)
    unknown_score = 1.0 - confidence
    detection_defined = len(np.unique(detection_truth)) == 2
    if detection_defined:
        auroc = _float(roc_auc_score(detection_truth, unknown_score))
        aupr = _float(average_precision_score(detection_truth, unknown_score))
    else:
        auroc = aupr = None
    if truth_unknown.any():
        u_precision, u_recall, u_f1, _ = precision_recall_fscore_support(
            detection_truth,
            predicted_unknown.astype(int),
            labels=[1],
            zero_division=0,
        )
        unknown_precision = _float(u_precision[0])
        unknown_recall = _float(u_recall[0])
        unknown_f1 = _float(u_f1[0])
    else:
        unknown_precision = unknown_recall = unknown_f1 = None
    known = ~truth_unknown
    known_labels = sorted(set(truth[known]))
    open_labels = [*known_labels, *([unknown_label] if truth_unknown.any() else [])]
    return {
        "open_macro_f1": _float(
            f1_score(
                truth,
                prediction,
                labels=open_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "known_macro_f1": _float(
            f1_score(
                truth[known],
                prediction[known],
                labels=known_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "known_accuracy": (
            _float(accuracy_score(truth[known], prediction[known]))
            if known.any()
            else 0.0
        ),
        "unknown_auroc": auroc,
        "unknown_aupr": aupr,
        "unknown_precision": unknown_precision,
        "unknown_recall": unknown_recall,
        "unknown_f1": unknown_f1,
        "unknown_class_metrics_defined": bool(truth_unknown.any()),
        "unknown_ranking_metrics_defined": bool(detection_defined),
        "unknown_prevalence": _float(truth_unknown.mean()),
        # An unknown detector that ranks true unknowns BELOW true knowns is worse than
        # no detector at all, and no amount of training-data curation can repair it: it
        # means the held-out populations are transcriptionally absorbed by a retained
        # class. Report it explicitly so a below-chance run can never be presented as a
        # comparable benchmark result. Chance is AUROC 0.5; the no-skill AUPR baseline is
        # the unknown prevalence.
        "unknown_detection_informative": (
            None
            if not detection_defined
            else bool(auroc > 0.5 and aupr > float(truth_unknown.mean()))
        ),
        # The collapse guard protects known populations from being rejected.
        # Correctly rejecting a true unknown must not count against it.
        "known_call_rate": (
            _float((~predicted_unknown[known]).mean()) if known.any() else 0.0
        ),
    }


def group_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    groups: Sequence[str],
) -> dict[str, dict[str, float | int]]:
    """Compact accuracy/macro-F1 report for each study or protocol."""

    truth = np.asarray(y_true, dtype=str)
    prediction = np.asarray(y_pred, dtype=str)
    groups = np.asarray(groups, dtype=str)
    if not (truth.shape == prediction.shape == groups.shape):
        raise ValueError("group metric inputs must be aligned")
    result = {}
    for group in sorted(set(groups)):
        keep = groups == group
        # Ground-truth label space only, for the same reason as classification_metrics.
        scored_labels = sorted(set(truth[keep]).difference({"unassigned"}))
        result[group] = {
            "n_cells": int(keep.sum()),
            "accuracy": _float(accuracy_score(truth[keep], prediction[keep])),
            "macro_f1": _float(
                f1_score(
                    truth[keep],
                    prediction[keep],
                    labels=scored_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
        }
    return result
