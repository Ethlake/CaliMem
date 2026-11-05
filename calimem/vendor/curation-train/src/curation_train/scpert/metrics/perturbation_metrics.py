"""
Evaluation metrics for single-cell perturbation prediction.

Implements the six perturbation-prediction metrics (documented in metrics/README.md and agent_docs/task_reference.md §5):
  1. Pearson-Δ correlation        (direction of the effect; higher better, [-1,1])
  2. Cosine similarity of logFC   (PerturBench `cosine_logfc`; higher better, [-1,1])
  3. MSE / RMSE on the effect      (magnitude; lower better, [0,∞))
  4. R² (variance explained) on Δ  (higher better, ≤1)
  5. DEG recovery (DES + Jaccard)  (top-K overlap; higher better, [0,1])
  6. PerturBench rank / transposed-rank (mode-collapse-aware specificity; lower better, [0,1], null≈0.5)

Everything operates on per-perturbation **effect vectors** Δ_p = mean(perturbed) − mean(control), one row per
held-out perturbation, G columns (genes). Inputs are aligned arrays P (predicted Δ) and T (true Δ), both shape
(N, G), row p of P aligned to row p of T. See README.md for the interface and the reference-implementation checks.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.distance import cdist

EPS = 1e-12


# ----------------------------------------------------------------------------- per-row helpers
def _check(P, T):
    P = np.asarray(P, dtype=float); T = np.asarray(T, dtype=float)
    if P.ndim == 1: P = P[None, :]
    if T.ndim == 1: T = T[None, :]
    assert P.shape == T.shape, f"P {P.shape} vs T {T.shape} must match"
    return P, T


def per_row_pearson(P, T):
    """Pearson correlation per row (mean-centered). A constant/degenerate PREDICTION against a real truth scores 0
    (no agreement) — NOT dropped; only a degenerate TRUTH row (undefined target) is NaN (skipped by nanmean)."""
    P, T = _check(P, T)
    Pc = P - P.mean(axis=1, keepdims=True)
    Tc = T - T.mean(axis=1, keepdims=True)
    num = (Pc * Tc).sum(axis=1)
    pv = (Pc ** 2).sum(axis=1)
    tv = (Tc ** 2).sum(axis=1)
    den = np.sqrt(pv * tv)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(den > EPS, num / den, np.where(tv > EPS, 0.0, np.nan))
    return r


def per_row_cosine(P, T):
    """Cosine similarity per row (NOT mean-centered). A zero/degenerate PREDICTION against a real truth scores 0
    (no agreement) — NOT dropped; only a zero TRUTH row (undefined target) is NaN (skipped by nanmean). This keeps a
    model from being rewarded for emitting a zero Δ on the perturbations it cannot predict."""
    P, T = _check(P, T)
    num = (P * T).sum(axis=1)
    pn = (P ** 2).sum(axis=1)
    tn = (T ** 2).sum(axis=1)
    den = np.sqrt(pn * tn)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(den > EPS, num / den, np.where(tn > EPS, 0.0, np.nan))
    return c


def per_row_mse(P, T):
    P, T = _check(P, T)
    return ((P - T) ** 2).mean(axis=1)


def per_row_r2(P, T):
    """R² of the prediction against the true Δ, per row: 1 - SS_res / SS_tot (SS_tot = var of true Δ)."""
    P, T = _check(P, T)
    ss_res = ((P - T) ** 2).sum(axis=1)
    ss_tot = ((T - T.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(ss_tot > EPS, 1.0 - ss_res / ss_tot, np.nan)
    return r2


# ----------------------------------------------------------------------------- public per-metric (mean over perts)
def pearson_delta(P, T):
    return float(np.nanmean(per_row_pearson(P, T)))

def cosine_logfc(P, T):
    return float(np.nanmean(per_row_cosine(P, T)))

def mse(P, T):
    return float(np.nanmean(per_row_mse(P, T)))

def rmse(P, T):
    # sqrt per-perturbation, then mean over perturbations (PerturBench `compare_perts` convention).
    return float(np.nanmean(np.sqrt(per_row_mse(P, T))))

def r2_delta(P, T):
    return float(np.nanmean(per_row_r2(P, T)))


# ----------------------------------------------------------------------------- DEG recovery (metric 5)
def _topk_sets(M, k):
    """For each row, the set of column indices with the k largest |values|."""
    A = np.abs(np.asarray(M, dtype=float))
    k = min(k, A.shape[1])
    idx = np.argpartition(-A, kth=k - 1, axis=1)[:, :k]
    return [set(row.tolist()) for row in idx]


def deg_recovery(P, T, k=20, true_deg=None):
    """
    DEG-recovery: did we recover the genes that actually change?
      - DES_p  = |D̂_p ∩ D_true_p| / |D_true_p|   (size-capped recall; predicted set capped to |D_true_p|)
      - Jacc_p = |D̂_p ∩ D_true_p| / |D̂_p ∪ D_true_p|

    `true_deg`: optional list (len N) of index-sets of the true DEGs per perturbation (from
    metrics.pseudobulk.compute_deg_sets, whose default is the GEARS convention — top-20 by |t-test score|, no
    p-cutoff; pass qval/method='wilcoxon' for a BH-significant set). If None, D_true_p = top-k genes by |true Δ| (the
    GEARS-style top-k-DE convention). The predicted set D̂_p is the top-|D_true_p| genes by |predicted Δ|.
    """
    P, T = _check(P, T)
    N = P.shape[0]
    if true_deg is None:
        true_sets = _topk_sets(T, k)                      # top-k by |true Δ|
    else:
        assert len(true_deg) == N
        # ordered DE-ranking list -> top-k set; pre-built (e.g. Wilcoxon-significant) set -> use as-is
        true_sets = [set(s) if isinstance(s, (set, frozenset)) else set(np.asarray(s)[:k].tolist())
                     for s in true_deg]
    absP = np.abs(P)
    des, jac = [], []
    order_P = np.argsort(-absP, axis=1)  # descending |pred|
    for p in range(N):
        Dt = true_sets[p]
        if len(Dt) == 0:
            des.append(np.nan); jac.append(np.nan); continue
        Dhat = set(order_P[p, :len(Dt)].tolist())     # cap predicted set to |D_true|
        inter = len(Dhat & Dt)
        des.append(inter / len(Dt))
        jac.append(inter / len(Dhat | Dt))
    return float(np.nanmean(des)), float(np.nanmean(jac))


def _true_topk(T, k, true_deg, p):
    """Ordered top-k true-DE gene indices for perturbation p: from `true_deg` (ranking list/set) else |T| row."""
    if true_deg is not None:
        d = true_deg[p]
        if isinstance(d, (set, frozenset)):
            d = list(d)
        return np.asarray(list(d))[:k]
    return np.argsort(-np.abs(T[p]))[:k]


def recall_at_k(P, T, k=50, true_deg=None):
    """
    PerturBench `top_k_recall`: |topk(pred) ∩ topk(true)| / k, equal-size top-k sets, mean over perturbations.
    Pred genes ranked by |Δ̂|; true genes by `true_deg` ranking (e.g. single-cell t-score) or |Δ| if None.
    """
    P, T = _check(P, T)
    N, G = P.shape
    k = min(k, G)
    vals = []
    for p in range(N):
        tt = set(_true_topk(T, k, true_deg, p).tolist())
        if not tt:                                   # no true-DE set -> undefined; skip (match deg_recovery/pearson_delta_de)
            vals.append(np.nan); continue
        tp = set(np.argsort(-np.abs(P[p]))[:k].tolist())
        vals.append(len(tp & tt) / k)
    return float(np.nanmean(vals))


def pearson_delta_de(P, T, k=20, true_deg=None):
    """
    GEARS `pearson_delta_de`: Pearson-Δ computed only over each perturbation's top-k true-DE genes, mean over perts.
    True-DE genes from `true_deg` (e.g. t-test ranking) or top-k by |Δ| if None.
    """
    P, T = _check(P, T)
    N = P.shape[0]
    rs = []
    for p in range(N):
        idx = _true_topk(T, k, true_deg, p)
        if len(idx) < 2:
            rs.append(np.nan); continue
        rs.append(per_row_pearson(P[p, idx], T[p, idx])[0])
    return float(np.nanmean(rs))


# ----------------------------------------------------------------------------- PerturBench rank (metric 6)
def _distance_matrix(Phat, Tobs, distance="rmse"):
    """Dmat[a,b] = dist(Phat[a], Tobs[b]) over all perturbation pairs."""
    Phat, Tobs = _check(Phat, Tobs)
    G = Phat.shape[1]
    if distance in ("rmse", "l2", "euclidean"):
        D = cdist(Phat, Tobs, metric="euclidean")
        if distance == "rmse":
            D = D / np.sqrt(G)
    elif distance == "cosine":
        # cdist cosine is NaN for any zero-norm row/col; treat undefined pairs as the max cosine distance (2) so a
        # zero-Δ prediction ranks worst instead of silently corrupting every other perturbation's rank.
        D = np.nan_to_num(cdist(Phat, Tobs, metric="cosine"), nan=2.0)   # 1 - cos
    elif distance in ("l1", "cityblock", "manhattan"):
        D = cdist(Phat, Tobs, metric="cityblock")
    else:
        raise ValueError(f"unknown distance {distance}")
    return D


def perturbench_rank(P, T, distance="rmse", transposed=False):
    """
    PerturBench rank metric (lower better, [0,1], random ≈ 0.5). Exposes mode/posterior collapse that fit
    metrics (RMSE, cosine) cannot. With Dmat[a,b] = dist(P_a, T_b):

      vanilla     rank_i  = (1/(N-1)) Σ_{j≠i} 1[ Dmat[j,i] ≤ Dmat[i,i] ]   (rank PREDICTIONS for fixed obs i)
      transposed  rankᵀ_i = (1/(N-1)) Σ_{j≠i} 1[ Dmat[i,j] ≤ Dmat[i,i] ]   (rank OBSERVATIONS for fixed pred i)

    Returns the mean over perturbations. 1 − transposed-rank ≡ the VCC Perturbation Discrimination Score.
    """
    P, T = _check(P, T)
    N = P.shape[0]
    if N < 2:
        return float("nan")
    D = _distance_matrix(P, T, distance)
    diag = np.diag(D).copy()
    ranks = np.empty(N)
    for i in range(N):
        if transposed:
            row = D[i, :]                                  # fixed prediction i vs all observations
            ranks[i] = (np.sum(row <= diag[i]) - 1) / (N - 1)   # −1 drops self (always ≤)
        else:
            col = D[:, i]                                  # all predictions vs fixed observation i
            ranks[i] = (np.sum(col <= diag[i]) - 1) / (N - 1)
    return float(ranks.mean())


def perturbation_discrimination_score(P, T, distance="cosine"):
    """VCC-style PDS = 1 − transposed-rank (higher better)."""
    return 1.0 - perturbench_rank(P, T, distance=distance, transposed=True)


# ----------------------------------------------------------------------------- one-call interface
def compute_metrics(P, T, k_deg=20, true_deg=None, rank_distances=("rmse", "cosine")):
    """
    Compute all six metrics on aligned per-perturbation effect matrices P (predicted Δ) and T (true Δ),
    each (N_perturbations, G_genes). Returns a flat dict. `true_deg` optionally supplies Wilcoxon DEG sets.
    """
    P, T = _check(P, T)
    des, jac = deg_recovery(P, T, k=k_deg, true_deg=true_deg)
    out = {
        "n_perturbations": int(P.shape[0]),
        "n_genes": int(P.shape[1]),
        "pearson_delta": pearson_delta(P, T),                       # GEARS pearson_delta
        "pearson_delta_de@20": pearson_delta_de(P, T, k=20, true_deg=true_deg),  # GEARS pearson_delta_de
        "cosine_logfc": cosine_logfc(P, T),                         # PerturBench cosine
        "mse": mse(P, T),
        "rmse": rmse(P, T),                                          # PerturBench RMSE (per-pert sqrt, then mean)
        "r2_delta": r2_delta(P, T),
        f"deg_recovery_DES@{k_deg}": des,                            # biotask-doc size-capped recall
        f"deg_recovery_Jaccard@{k_deg}": jac,                        # biotask-doc Jaccard
        "recall@50": recall_at_k(P, T, k=50, true_deg=true_deg),     # PerturBench top_k_recall
    }
    for d in rank_distances:
        out[f"rank_{d}"] = perturbench_rank(P, T, distance=d, transposed=False)
        out[f"rank_transposed_{d}"] = perturbench_rank(P, T, distance=d, transposed=True)
    return out
