"""Evaluation entry points for the annotation benchmark."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .calibration import calibration_metrics, expected_calibration_error
from .classification import classification_metrics, group_metrics, open_set_metrics


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    confidence: Sequence[float],
    known_confidence: Sequence[float] | None = None,
    probabilities: np.ndarray,
    classes: Sequence[str],
    groups: Sequence[str] | None = None,
    open_set: bool = False,
    unknown_label: str = "unknown",
) -> dict[str, Any]:
    # The scored label space excludes `unknown` on any split that has no true unknowns
    # (open-set validation, by design), so a rejected-but-never-correct `unknown`
    # prediction cannot enter as a zero-support class.
    result = classification_metrics(y_true, y_pred, unassigned_label="unassigned")
    result["calibration"] = calibration_metrics(
        y_true,
        y_pred,
        confidence,
        probabilities,
        classes,
        rejected=(np.asarray(y_pred, dtype=str) == unknown_label) if open_set else None,
        known_confidence=known_confidence if open_set else None,
    )
    if open_set:
        if known_confidence is None:
            raise ValueError("open-set evaluation requires pre-rejection known_confidence")
        result.update(
            open_set_metrics(
                y_true,
                y_pred,
                known_confidence,
                unknown_label=unknown_label,
            )
        )
    if groups is not None:
        result["by_group"] = group_metrics(y_true, y_pred, groups)
    return result


__all__ = [
    "calibration_metrics",
    "classification_metrics",
    "evaluate_predictions",
    "expected_calibration_error",
    "group_metrics",
    "open_set_metrics",
]
