# Metrics

The six evaluation metrics from `biotask_sc_perturbation_prediction.md` (§ Common metrics). All operate on
per-perturbation **effect vectors** Δ_p = mean(perturbed) − mean(matched control), one row per held-out
perturbation, G gene columns. Inputs are aligned arrays `P` (predicted Δ) and `T` (true Δ), shape `(N, G)`.

| metric | function | direction | range |
|---|---|---|---|
| Pearson-Δ correlation | `pearson_delta(P, T)` | higher | [−1, 1] |
| Cosine similarity of logFC | `cosine_logfc(P, T)` | higher | [−1, 1] |
| MSE / RMSE on the effect | `mse(P, T)`, `rmse(P, T)` | lower | [0, ∞) |
| R² (variance explained) on Δ | `r2_delta(P, T)` | higher | ≤ 1 |
| DEG recovery (DES + Jaccard) | `deg_recovery(P, T, k, true_deg)` | higher | [0, 1] |
| PerturBench rank / transposed-rank | `perturbench_rank(P, T, distance, transposed)` | **lower** | [0, 1], null ≈ 0.5 |

`compute_metrics(P, T, k_deg=20, true_deg=None, rank_distances=("rmse","cosine"))` returns all of them as a dict.
`perturbation_discrimination_score(P, T)` = 1 − transposed-rank (the VCC PDS; higher better).

### The rank metric (metric 6)

Exposes mode/posterior collapse that fit metrics (RMSE, cosine) miss. With `Dmat[a,b] = dist(P_a, T_b)`:

```
vanilla     rank_i  = (1/(N-1)) Σ_{j≠i} 1[ Dmat[j,i] ≤ Dmat[i,i] ]   # rank PREDICTIONS for a fixed observation
transposed  rankᵀ_i = (1/(N-1)) Σ_{j≠i} 1[ Dmat[i,j] ≤ Dmat[i,i] ]   # rank OBSERVATIONS for a fixed prediction
```

`≤` (with the self-term removed) is faithful to PerturBench. A perfectly specific model → 0; a random predictor
→ ≈ 0.5; a fully-collapsed model (identical predictions for every perturbation) → 1.0 (ties all count). Pair each
fit metric with its rank counterpart: a strong fit + near-random rank is the signature of collapse.

### DEG recovery (metric 5)

`true_deg` (optional, length N) supplies the Wilcoxon-DEG index-sets per perturbation
(`pseudobulk.compute_deg_sets`, q<0.05). If `None`, the true set is the top-k genes by |true Δ| (GEARS-style
top-k-DE). The predicted set is the top-|D_true| genes by |predicted Δ| (size-capped, so "call everything"
cannot win). DES = capped recall; Jaccard = symmetric overlap.

## Pseudobulk / effect / DEG helpers (`pseudobulk.py`)

- `pseudobulk_means(adata, group_keys, layer)` → (meta, M) mean expression per group.
- `pseudobulk_effect(adata, group_key='perturbation', control_label='control', covariate_keys=None, layer=None,
  control_mean=None)` → dict with `keys, delta (N×G), genes, pert, control_mean`. `covariate_keys` matches controls
  within covariate groups (lever A1 / transfer). `control_mean` lets you reference the truth to a *different*
  AnnData's controls (held-out test splits often have no control cells).
- `align_effects(pred, true)` → shared keys + aligned `P, T`.
- `compute_deg_sets(adata, group_key, control_label, qval=0.05, n_top=None, method='wilcoxon')` → true DEG sets via
  `scanpy.tl.rank_genes_groups` (the GEARS / standard convention).

## Verification

`pearson_delta`, `cosine_logfc`, `r2_delta` match `scipy.stats.pearsonr`, `sklearn cosine_similarity`,
`sklearn.metrics.r2_score` to ~1e-16 (per-row). The rank metric satisfies the documented properties (perfect→0,
null→0.5, PDS = 1−rankᵀ), and follow the PerturBench (cosine, rank) and GEARS (pearson-Δ, DE) conventions.

> Note: `X = log1p(CP10k)`; the "logFC" here is the difference of log-normalized pseudobulk means (Δ), the
> `cosine_logfc` convention used by PerturBench/PerturBench-style benchmarks — not a log2 ratio.
