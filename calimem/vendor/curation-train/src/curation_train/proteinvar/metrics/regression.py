"""The frozen scorer. Labels enter here and nowhere else.

METRIC PANEL AND WHY THESE
--------------------------
Every scored metric carries a commonality rank recording how widely the FIELD reports it, so
a reader can tell a statistic everyone reports from one that exists only inside one benchmark.
The ranks are machine-readable in `METRIC_COMMONALITY`.

    R1  universal -- reported in essentially every paper on the task
    R2  field standard -- reported by the reference benchmarks of this task
    R3  occasional -- a minority of papers, or common in general ML but not here

`spearman` is the headline because it is what ProteinGym ranks on: DMS assay scores are on
arbitrary per-assay scales with non-linear compression at the extremes, so a rank statistic is
the only thing comparable across assays. Pearson and RMSE are reported as diagnostics but are
not the headline for exactly that reason -- an assay whose scores are log-compressed can have
excellent rank agreement and mediocre RMSE, and the RMSE is telling you about the assay's
scale rather than the model's quality.

GUARDS
------
Guards are NOT field metrics and must not be judged on how commonly they are reported. They
exist because this benchmark lets an agent vary the training data, so the headline can be
gamed or silently degenerate in ways an ordinary benchmark never has to defend against.

`constant_prediction` is the load-bearing one here. Spearman of a constant vector against
anything is undefined -- scipy returns NaN. Without the guard, the `mean` control would report
`null` and be indistinguishable from a crash; with it, the degenerate case is named. It also
catches a real failure mode of the trained models: a head that collapses to predicting the
training mean looks like "a low score" but is actually "no model at all".
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import matthews_corrcoef, roc_auc_score

METRICS_VERSION = "1.0.0"

#: the scored panel, in report order
SCORED_KEYS = ("spearman", "ndcg", "top_decile_recall", "auc", "mcc", "pearson", "rmse")

#: (rank, who establishes / reports it)
METRIC_COMMONALITY: dict[str, tuple[str, str]] = {
    "spearman": (
        "R1",
        "the headline of ProteinGym (Notin et al. 2023) and of essentially every DMS "
        "variant-effect paper; rank-based, so comparable across assays with different scales",
    ),
    "ndcg": (
        "R2",
        "reported by ProteinGym; weights agreement at the top of the ranking, which is the "
        "part a protein engineer actually uses",
    ),
    "top_decile_recall": (
        "R2",
        "ProteinGym's top-K recall; fraction of the truly best variants recovered in the "
        "predicted top decile",
    ),
    "auc": (
        "R2",
        "ProteinGym reports AUC against the assay's own binarized label (DMS_score_bin)",
    ),
    "mcc": (
        "R2",
        "reported alongside AUC by ProteinGym on the binarized label; robust to class skew",
    ),
    "pearson": (
        "R3",
        "common in general regression reporting; diagnostic here because DMS scores are "
        "non-linearly compressed, so it measures the assay's scale as much as the model",
    ),
    "rmse": (
        "R3",
        "common in general regression reporting; per-assay scale makes it non-comparable "
        "across datasets, so it is a diagnostic and never the headline",
    ),
}


def _ndcg(truth: np.ndarray, prediction: np.ndarray) -> float:
    """NDCG with the assay score as gain, shifted to be non-negative.

    Gains must be non-negative; DMS scores routinely are not (this package ships an assay
    ranging to -5.75). Shifting by the minimum is the standard fix and is order-preserving,
    so the ranking NDCG measures is unchanged.
    """
    gain = truth - truth.min()
    if gain.sum() <= 0:
        return float("nan")
    order = np.argsort(-prediction, kind="mergesort")
    ideal = np.argsort(-gain, kind="mergesort")
    discount = 1.0 / np.log2(np.arange(2, len(truth) + 2))
    dcg = float((gain[order] * discount).sum())
    idcg = float((gain[ideal] * discount).sum())
    return dcg / idcg if idcg > 0 else float("nan")


def _top_decile_recall(truth: np.ndarray, prediction: np.ndarray) -> float:
    k = max(1, int(round(0.10 * len(truth))))
    true_top = set(np.argsort(-truth, kind="mergesort")[:k].tolist())
    pred_top = set(np.argsort(-prediction, kind="mergesort")[:k].tolist())
    return len(true_top & pred_top) / k


def compute_metrics(
    truth: Sequence[float],
    prediction: Sequence[float],
    binary_label: Sequence[int] | None = None,
    *,
    constant_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Score one evaluation cohort. `truth` is read here and nowhere else in the package."""
    y = np.asarray(truth, dtype=float)
    p = np.asarray(prediction, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("truth and prediction must be aligned one-dimensional arrays")
    if len(y) < 3:
        raise ValueError(f"need at least 3 evaluation variants, got {len(y)}")

    finite = np.isfinite(p)
    n_nonfinite = int((~finite).sum())
    # Spread is only meaningful over finite values. If NOTHING is finite there is no spread to
    # report, and reporting 0.0 would be a fabricated number that also makes the prediction look
    # "constant" -- a diverged fit misdiagnosed as a collapsed one. `None` says "not measurable".
    spread = float(np.nanstd(p[finite])) if finite.any() else None
    constant = bool(spread is not None and spread <= constant_tolerance)

    result: dict[str, Any] = {
        "metrics_version": METRICS_VERSION,
        "n_eval": int(len(y)),
        # --- guards -----------------------------------------------------------------
        # A constant prediction has no rank order, so every rank statistic below is
        # undefined rather than bad. Reporting `null` plus this flag is the difference
        # between "the model is degenerate" and "the scorer crashed".
        "constant_prediction": constant,
        "prediction_std": spread,
        "n_nonfinite_predictions": n_nonfinite,
        "predictions_all_finite": bool(n_nonfinite == 0),
    }

    # `truth` is guarded too, not just `prediction`. It should never be non-finite -- 
    # data/validate.py rejects a canonical file whose target is not finite -- but the guard is
    # here rather than assumed, because without it a NaN in truth makes target_sd NaN, leaves
    # the `target_sd <= 0` test False so no reason is recorded, and returns rmse=NaN alongside
    # score_valid=True. The runner's JSON writer then renders that NaN as `null`, publishing
    # `rmse: null` next to `score_valid: true` -- a run that computed nothing, stamped valid.
    n_nonfinite_truth = int((~np.isfinite(y)).sum())
    if constant or n_nonfinite > 0 or n_nonfinite_truth > 0:
        for key in SCORED_KEYS:
            result[key] = None
        # RMSE SURVIVES a merely-constant prediction, matching the sibling regression packages.
        # A constant is exactly the reference RMSE is defined against, so nulling it removed the
        # only calibration anchor the package has: the `mean` control shipped with rmse: null,
        # leaving nothing to read the other models' RMSE against. It is still not a valid SCORE --
        # score_valid stays false and every rank statistic stays null, because a constant has no
        # rank order -- but the number is meaningful and is reported. It is NOT restored when the
        # prediction or the truth is non-finite, where nothing is computable.
        if constant and n_nonfinite == 0 and n_nonfinite_truth == 0:
            result["rmse"] = float(np.sqrt(np.mean((p - y) ** 2)))
        # Keep the key set identical on every path. A consumer that reads `binary_metrics_defined`
        # should not have to know whether a guard fired to know the field exists.
        result["binary_metrics_defined"] = False
        result["score_valid"] = False
        # Non-finiteness is reported FIRST when both apply. A diverged fit that produced NaN is
        # a different failure from a head that collapsed to a constant, and the non-finite count
        # is the one that tells you which.
        result["invalid_reason"] = (
            f"{n_nonfinite_truth} of {len(y)} evaluation targets are non-finite"
            if n_nonfinite_truth > 0
            else f"{n_nonfinite} of {len(p)} predictions are non-finite" if n_nonfinite > 0
            else "constant prediction (no rank order)"
        )
        return result

    result["spearman"] = float(spearmanr(p, y).statistic)
    result["pearson"] = float(pearsonr(p, y).statistic)
    result["rmse"] = float(np.sqrt(np.mean((p - y) ** 2)))
    result["ndcg"] = float(_ndcg(y, p))
    result["top_decile_recall"] = float(_top_decile_recall(y, p))

    # The binarized label is the assay's own, using ProteinGym's per-assay cutoff. If a
    # cohort happens to be single-class the two classification metrics are undefined; that
    # is disclosed rather than reported as zero.
    if binary_label is not None:
        b = np.asarray(binary_label, dtype=int)
        if len(np.unique(b)) == 2:
            result["auc"] = float(roc_auc_score(b, p))
            # By RANK, not by value: `p > median` selects zero rows whenever half or more of the
            # predictions tie at the top, publishing mcc = exactly 0.0 for a model that is not
            # degenerate. Splitting at the rank position always calls the intended half positive.
            _k = len(p) - len(p) // 2
            _order = np.argsort(-p, kind="mergesort")
            _hard = np.zeros(len(p), dtype=int)
            _hard[_order[:_k]] = 1
            result["mcc"] = float(matthews_corrcoef(b, _hard))
            result["binary_metrics_defined"] = True
        else:
            result["auc"] = None
            result["mcc"] = None
            result["binary_metrics_defined"] = False
            result["binary_undefined_reason"] = "evaluation cohort is single-class"
    else:
        result["auc"] = None
        result["mcc"] = None
        result["binary_metrics_defined"] = False

    result["score_valid"] = True
    _finalise(result, y)
    return result


def _finalise(result: dict, y: np.ndarray, scored_keys=None) -> None:
    """Last gate before a number is published: it must be FINITE, and a degenerate cohort must say so.

    Two failure modes survive the input guards above and were reaching results marked valid.

    1. OVERFLOW. Predictions can be perfectly finite and still large enough that ``(p - y) ** 2``
       overflows float64, so rmse/r2 come out ``inf`` while every input check passed. Measured to
       begin around |pred| ~ 1e155. The runner's JSON writer renders that ``inf`` as ``null``, so the
       published record read ``rmse: null`` beside ``score_valid: true``.
    2. A ZERO-VARIANCE EVALUATION COHORT. Truth is finite, so the truth guard is silent, but a
       constant has no rank order, so spearman and pearson are NaN -- again serialised to ``null``
       next to ``score_valid: true``.

    Both cases now null the offending metric, mark the run invalid, and name the cause.
    """
    keys = scored_keys if scored_keys is not None else SCORED_KEYS
    reasons: list[str] = []
    if len(y) > 1 and float(np.std(y, ddof=0)) <= 0:
        reasons.append("evaluation targets have zero variance; every correlation is undefined")
    bad = sorted(k for k in keys
                 if isinstance(result.get(k), float) and not np.isfinite(result[k]))
    if bad:
        reasons.append("non-finite metric(s) after scoring: " + ", ".join(bad)
                       + " -- predictions were finite but large enough to overflow the squared error")
    # Sweep EVERY float in the record, not just the scored panel. `prediction_std` and `target_sd`
    # are descriptive fields computed before the guards, and both overflow on exactly the inputs
    # that trip this function -- so restricting the sweep to `keys` left `prediction_std: inf` and
    # `target_sd: nan` sitting in a result the runner then had to sanitise downstream. A record
    # this function has already declared invalid should not carry a non-finite number anywhere.
    stray = [k for k, v in result.items()
             if isinstance(v, float) and not np.isfinite(v) and k not in keys]
    if stray and not reasons:
        reasons.append("non-finite value(s) in " + ", ".join(sorted(stray)))
    if not reasons:
        return
    for k in list(result):
        if isinstance(result.get(k), float) and not np.isfinite(result[k]):
            result[k] = None
    result["score_valid"] = False
    prior = result.get("invalid_reason")
    parts: list[str] = []
    for piece in ([prior] if prior else []) + reasons:
        for chunk in str(piece).split("; "):
            # A caller may already have recorded the same degeneracy; do not say it twice.
            if chunk and chunk not in parts:
                parts.append(chunk)
    result["invalid_reason"] = "; ".join(parts)
