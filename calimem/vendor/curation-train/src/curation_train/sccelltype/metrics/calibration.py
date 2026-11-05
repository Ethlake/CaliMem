"""Confidence calibration diagnostics.

Binning convention: **15 equal-width bins on [0, 1]** (Guo et al. 2017,
"On Calibration of Modern Neural Networks", ICML). Equal-width and equal-mass binning
give materially different numbers on a discriminating model, so the choice is stated
rather than left implicit.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def expected_calibration_error(
    correct: Sequence[bool], confidence: Sequence[float], *, n_bins: int = 15
) -> float:
    """Equal-width ECE on [0, 1].

    Confidences are CLIPPED into [0, 1] rather than dropped. Dropping them from the
    numerator while leaving them in the denominator makes a fully out-of-range input
    return 0.0 -- a perfect calibration score for a model whose confidences are not
    probabilities at all.
    """
    correct = np.asarray(correct, dtype=float)
    confidence = np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0)
    if correct.shape != confidence.shape:
        raise ValueError("correctness and confidence must be aligned")
    if not len(correct):
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(correct)
    error = 0.0
    for i in range(n_bins):
        keep = (confidence > edges[i]) & (confidence <= edges[i + 1])
        if i == 0:
            keep |= confidence == 0
        if keep.any():
            error += keep.sum() / total * abs(correct[keep].mean() - confidence[keep].mean())
    return float(error)


def calibration_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidence: Sequence[float],
    probabilities: np.ndarray,
    classes: Sequence[str],
    *,
    rejected: Sequence[bool] | None = None,
    known_confidence: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Expected calibration error, plus its open-set decomposition.

    Only ECE is reported. Known-class NLL and multiclass Brier were retired: both are
    standard in the ML calibration literature and near-absent from the single-cell
    annotation literature, and ECE already covers the probability-quality axis. The count of
    cells whose true class is represented (`calibration_known_n`) is kept, because it is what
    tells a reader how much of the cohort the statistic was computed on.

    On an open-set run the headline ``expected_calibration_error`` is **not** a pure
    calibration number: every rejected cell is scored as an incorrect call at confidence
    ``1 - known_confidence``, so the statistic is monotone in the rejection rate and is
    not comparable with a closed-set dataset. Pass ``rejected`` and ``known_confidence``
    to also get the two decomposed numbers that are comparable:

    - ``expected_calibration_error_accepted`` -- ECE over accepted calls only;
    - ``known_posterior_ece``                 -- ECE of the underlying known-class
      posterior over every cell, ignoring the rejection rewrite.
    """

    truth = np.asarray(y_true, dtype=str)
    prediction = np.asarray(y_pred, dtype=str)
    confidence = np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0)
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
    classes = np.asarray(classes, dtype=str)
    if probabilities.shape != (len(truth), len(classes)):
        raise ValueError("probability matrix does not align with truth/classes")
    class_index = {label: i for i, label in enumerate(classes)}
    represented = np.asarray([label in class_index for label in truth])
    correct = truth == prediction
    result: dict[str, Any] = {
        "expected_calibration_error": expected_calibration_error(correct, confidence),
        "calibration_bins": 15,
        "calibration_binning": "equal-width on [0, 1] (Guo et al. 2017)",
        "calibration_known_n": int(represented.sum()),
    }
    if rejected is not None:
        rejected = np.asarray(rejected, dtype=bool)
        if rejected.shape != truth.shape:
            raise ValueError("rejected mask must align with truth")
        accepted = ~rejected
        result["rejected_fraction"] = float(rejected.mean())
        result["expected_calibration_error_accepted"] = (
            expected_calibration_error(correct[accepted], confidence[accepted])
            if accepted.any()
            else None
        )
    if known_confidence is not None:
        known_confidence = np.clip(np.asarray(known_confidence, dtype=float), 0.0, 1.0)
        if known_confidence.shape != truth.shape:
            raise ValueError("known_confidence must align with truth")
        # Correctness of the underlying known-class argmax, before any rejection rewrite.
        argmax_label = classes[np.asarray(probabilities).argmax(axis=1)]
        result["known_posterior_ece"] = expected_calibration_error(
            truth == argmax_label, known_confidence
        )
    return result
