"""
Pseudobulk aggregation, control-referenced effect (Δ / logFC) construction, and Wilcoxon DEG sets.

These helpers turn a single-cell AnnData (the unified format) into the per-perturbation **effect matrices**
the metrics and models consume:  Δ_p = mean(perturbed cells of p) − mean(matched control cells), in the
representation of `X` (log1p-CP10k by default) — i.e. a pseudobulk log fold-change.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd


def _covkey(vals):
    """Canonical covariate key: stringify each value. obs covariate dtypes vary across datasets (e.g.
    mcfaline23's `dose` is float64 while cell_line/condition are string categoricals), and the model featurizer
    keys its `control_mean_` by `obs[k].astype(str)`. If we don't stringify identically here, the lookup misses
    on every group and silently falls back to a global control mean — which inflates the covariate-transfer score."""
    return tuple(str(v) for v in vals)


def _dense_mean(adata, mask, layer=None):
    X = adata.layers[layer] if layer is not None else adata.X
    Xm = X[mask]
    m = np.asarray(Xm.mean(axis=0))
    return np.ravel(m)


def pseudobulk_means(adata, group_keys=("perturbation",), layer=None, min_cells=0):
    """
    Mean expression vector per group defined by `group_keys`. Returns (meta_df, M) where M is
    (n_groups, n_genes) and meta_df has the group key columns + `ncells`. Uses `X` unless `layer` given.
    """
    if isinstance(group_keys, str):
        group_keys = (group_keys,)
    obs = adata.obs
    grp = obs.groupby(list(group_keys), observed=True).indices  # dict tuple-> row indices
    rows, meta = [], []
    for key, idx in grp.items():
        if len(idx) < min_cells:
            continue
        mask = np.zeros(adata.n_obs, dtype=bool); mask[idx] = True
        rows.append(_dense_mean(adata, mask, layer))
        key = key if isinstance(key, tuple) else (key,)
        meta.append(list(key) + [len(idx)])
    M = np.vstack(rows) if rows else np.zeros((0, adata.n_vars))
    meta_df = pd.DataFrame(meta, columns=list(group_keys) + ["ncells"])
    return meta_df, M


def control_means(adata, group_key="perturbation", control_label="control", covariate_keys=None, layer=None):
    """Per-covariate (or global) mean of `adata`'s OWN control cells, keyed by `_covkey` (stringified). Empty groups
    are omitted. Used both to build the effect reference and to re-anchor truth+prediction to a split's own controls."""
    cov = list(covariate_keys) if covariate_keys else []
    is_ctrl = adata.obs[group_key].astype(str).values == control_label
    cm = {}
    if cov:
        cobs = adata.obs.loc[is_ctrl]
        for key, sub in cobs.groupby(cov, observed=True):
            mask = np.zeros(adata.n_obs, dtype=bool)
            mask[adata.obs.index.get_indexer(sub.index)] = True
            if mask.any():
                cm[_covkey(key if isinstance(key, tuple) else (key,))] = _dense_mean(adata, mask, layer)
    elif is_ctrl.any():
        cm["__global__"] = _dense_mean(adata, is_ctrl, layer)
    return cm


def pseudobulk_effect(adata, group_key="perturbation", control_label="control",
                      covariate_keys=None, layer=None, min_cells=0, control_mean=None):
    """
    Build control-referenced per-perturbation effects Δ_p (pseudobulk logFC).

    covariate_keys: if given (e.g. ['cell_line','condition']), each perturbation's mean and the control mean
      are computed *within* the same covariate group and matched (lever A1 matched controls / transfer setup);
      a perturbation appears once per covariate group it occurs in, keyed by (pert, *covariates).
      If None, one global control mean is subtracted from each perturbation's global mean.

    control_mean: optional precomputed dict (covariate-tuple -> vector, or {'__global__': vec}) to subtract.
      Use this when the controls live in a *different* AnnData than the perturbed cells (e.g. building the
      test-set truth against the train-set controls — held-out test splits often contain no control cells).
      When given, controls are NOT recomputed from `adata`.

    Returns dict with:
      keys   : list of group keys (str for pert-only, else tuple)
      delta  : (N, G) true effect matrix Δ
      genes  : np.ndarray of gene names
      pert   : np.ndarray of the perturbation label per row
      meta   : DataFrame (keys + ncells + covariates)
      control_mean : dict covariate-tuple -> control mean vector (or {'__global__': vec})
    """
    genes = np.asarray(adata.var_names)
    cov = list(covariate_keys) if covariate_keys else []
    is_ctrl = adata.obs[group_key].astype(str).values == control_label

    # control means: use the supplied dict, else compute from adata's own controls (global or per covariate group)
    if control_mean is None:
        control_mean = control_means(adata, group_key, control_label, covariate_keys, layer)
    else:
        control_mean = {k: np.asarray(v) for k, v in control_mean.items()}

    # perturbation means
    group_keys = [group_key] + cov
    meta_df, M = pseudobulk_means(adata, group_keys=group_keys, layer=layer, min_cells=min_cells)
    keep = meta_df[group_key].astype(str).values != control_label
    meta_df, M = meta_df.loc[keep].reset_index(drop=True), M[keep]

    delta = np.empty_like(M)
    keys, pert = [], []
    for r in range(len(meta_df)):
        row = meta_df.iloc[r]
        if cov:
            ckey = _covkey(row[c] for c in cov)
            cmean = control_mean.get(ckey)
            if cmean is None:                       # no matched control -> fall back to the model's global control
                warnings.warn(
                    f"pseudobulk_effect: no per-covariate control mean for {ckey}; falling back to the global "
                    f"(pooled) control — this biases the covariate-transfer effect toward the pooled baseline. "
                    f"Available control keys look like {[k for k in control_mean if k != '__global__'][:2]}. Check "
                    f"that covariate-key dtypes match between the model's control_mean_ and the data.", RuntimeWarning)
                cmean = control_mean.get("__global__")   # SAME vector the model's prediction falls back to -> cancels
                if cmean is None:
                    cmean = np.mean([v for k_, v in control_mean.items() if k_ != "__global__"], axis=0)
            keys.append((row[group_key], *ckey))
        else:
            cmean = control_mean["__global__"]
            keys.append(row[group_key])
        delta[r] = M[r] - cmean
        pert.append(row[group_key])
    return dict(keys=keys, delta=delta, genes=genes, pert=np.asarray(pert),
                meta=meta_df, control_mean=control_mean)


def align_effects(pred, true):
    """
    Align a predicted and a true effect dict (each {key: vector}) on their shared keys.
    Returns (keys, P, T) with P, T shape (n_shared, G). Keys are sorted for determinism.
    """
    shared = sorted(set(pred) & set(true), key=str)
    if not shared:
        raise ValueError("no shared perturbation keys between prediction and truth")
    P = np.vstack([np.asarray(pred[k], dtype=float) for k in shared])
    T = np.vstack([np.asarray(true[k], dtype=float) for k in shared])
    return shared, P, T


def compute_de_ranking(adata, group_key="perturbation", control_label="control",
                       method="t-test", layer=None, use_raw=False):
    """
    Per-perturbation DE-gene ranking via scanpy.tl.rank_genes_groups, ranked by |score| (`rankby_abs=True`,
    reference=control). This is the GEARS convention (method='t-test') and the basis for PerturBench top-k recall
    (use method='t-test_overestim_var'). Returns dict pert -> np.ndarray of gene-INDICES, descending |score|.
    Operates on `X` (expects log-normalized) unless `layer` given.
    """
    import scanpy as sc
    a = adata if layer is None else adata.copy()
    if layer is not None:
        a.X = a.layers[layer]
    gi = {g: i for i, g in enumerate(a.var_names)}
    groups = [g for g in a.obs[group_key].astype(str).unique() if g != control_label]
    sc.tl.rank_genes_groups(a, groupby=group_key, groups=groups, reference=control_label,
                            method=method, rankby_abs=True, pts=False)
    names = a.uns["rank_genes_groups"]["names"]
    return {g: np.asarray([gi[s] for s in np.asarray(names[g]) if s in gi]) for g in groups}


def compute_deg_sets(adata, group_key="perturbation", control_label="control",
                     n_top=20, qval=None, method="t-test", layer=None, use_raw=False):
    """
    True DEG sets per perturbation. Default = GEARS convention: top-`n_top` genes by |t-test score|
    (rankby_abs, reference=control), no p-cutoff. Set `qval` (and method='wilcoxon') for the BH-significant set
    instead. Returns dict pert -> set(gene-index).
    """
    import scanpy as sc
    a = adata if layer is None else adata.copy()
    if layer is not None:
        a.X = a.layers[layer]
    gi = {g: i for i, g in enumerate(a.var_names)}
    groups = [g for g in a.obs[group_key].astype(str).unique() if g != control_label]
    sc.tl.rank_genes_groups(a, groupby=group_key, groups=groups, reference=control_label,
                            method=method, rankby_abs=True, pts=False)
    res = a.uns["rank_genes_groups"]
    out = {}
    for g in groups:
        names = np.asarray(res["names"][g])
        if qval is not None:
            names = names[np.asarray(res["pvals_adj"][g]) < qval]
        if n_top is not None:
            names = names[:n_top]
        out[g] = set(gi[s] for s in names if s in gi)
    return out
