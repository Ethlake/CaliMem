"""
Linear / additive baselines — the field-standard "reality-check" model for perturbation prediction
(Ahlmann-Eltze, Huber & Anders, *Nat Methods* 2025: deep models do not yet beat these).

LinearAdditiveModel learns each perturbation's control-referenced pseudobulk effect Δ from the training cells and
predicts held-out (perturbation × context) effects by:
  - transfer  : Δ̂(p, c_held-out) = mean over training contexts of Δ(p, ·)        [p seen in other contexts]
  - additive  : Δ̂(A_B)            = Δ̂(A) + Δ̂(B)                                  [unseen combination of seen singles]
This single model covers both task types in the four datasets (Norman19 combos = additive; McFaline23/Jiang24/
Frangieh21 within-dataset covariate transfer = context-averaged effect). It is the closed-form of an additive ridge
with no penalty; a ridge-shrunk variant is exposed via `shrinkage`.

The ADDITIVE path is verified identical to const-ae's `run_additive_model` (Δ̂(A_B)=Δ̂(A)+Δ̂(B) onto control, plain
single means). The TRANSFER path (mean over training contexts) is a simple *within-dataset* covariate-transfer
baseline — NOT const-ae's *cross-dataset* "linear transfer" baseline (which is lemur-PCA(30) + ridge(0.1) regressing
one dataset's perturbation embeddings on a reference dataset's). Our task is within-dataset covariate transfer, so
the context-averaged effect is the appropriate simple linear baseline here.
"""
from __future__ import annotations
import numpy as np
from .base import PerturbationModel, parse_combo


class LinearAdditiveModel(PerturbationModel):
    def __init__(self, mode="auto", shrinkage=0.0):
        """
        mode : 'auto'     -> use the whole-label effect if the perturbation was seen in training, else additive
               'additive' -> always compose from single-gene effects (Δ̂(combo)=ΣΔ̂(gene))
               'mean'      -> only the whole-label effect; unseen labels -> 0 (no-change)
        shrinkage : λ≥0, shrink each learned Δ toward 0 by n/(n+λ) where n = #training groups behind it (ridge-like).
        """
        super().__init__()
        assert mode in ("auto", "additive", "mean")
        self.mode = mode
        self.shrinkage = float(shrinkage)

    def fit(self, adata, group_key="perturbation", control_label="control", covariate_keys=None, layer=None):
        from metrics.pseudobulk import pseudobulk_effect
        eff = pseudobulk_effect(adata, group_key=group_key, control_label=control_label,
                                covariate_keys=covariate_keys, layer=layer)
        self.genes_ = np.asarray(eff["genes"])
        G = len(self.genes_)
        delta, perts = eff["delta"], np.asarray(eff["pert"])

        # whole-label effect = mean Δ over the training (covariate) groups of that label, with optional shrinkage
        self.label_delta_, self.label_n_ = {}, {}
        for p in np.unique(perts):
            rows = delta[perts == p]
            n = len(rows)
            d = rows.mean(axis=0)
            if self.shrinkage > 0:
                d = d * (n / (n + self.shrinkage))
            self.label_delta_[str(p)] = d
            self.label_n_[str(p)] = n

        # single-gene effects (for additive composition of unseen combos): from pure-single training rows
        self.single_delta_ = {p: d for p, d in self.label_delta_.items() if len(parse_combo(p)) == 1}

        # control means per covariate group (for mapping Δ -> mean expression)
        self.control_mean_ = {k: np.asarray(v) for k, v in eff["control_mean"].items()}
        self.global_control_ = np.mean(list(self.control_mean_.values()), axis=0)
        self._zero = np.zeros(G)
        self.fitted_ = True
        return self

    def _effect_for(self, pert):
        genes = parse_combo(pert)
        if self.mode != "additive" and pert in self.label_delta_:
            return self.label_delta_[pert]                       # transfer / seen-label
        if self.mode == "mean":
            return self._zero                                    # unseen label, mean mode -> no change
        # additive composition over constituent singles (unseen-combo / additive mode)
        acc = np.zeros_like(self._zero)
        for g in genes:
            acc = acc + self.single_delta_.get(g, self.label_delta_.get(g, self._zero))
        return acc

    def predict_delta(self, queries):
        assert self.fitted_, "call fit() first"
        out = {}
        for q in queries:
            pert, _ = self._split_key(q)
            out[q] = self._effect_for(str(pert))
        return out

    def _control_mean(self, cov):
        if "__global__" in self.control_mean_:
            return self.control_mean_["__global__"]
        return self.control_mean_.get(cov, self.global_control_)


class MeanBaseline(PerturbationModel):
    """Trivial 'predict control / no change' baseline (Δ̂ ≡ 0) = const-ae's 'No Change' line. The reference the
    metrics warn can be competitive on RMSE for transfer yet fails rank/cosine/DEG."""
    def fit(self, adata, group_key="perturbation", control_label="control", covariate_keys=None, layer=None):
        from metrics.pseudobulk import pseudobulk_effect
        eff = pseudobulk_effect(adata, group_key=group_key, control_label=control_label,
                                covariate_keys=covariate_keys, layer=layer)
        self.genes_ = np.asarray(eff["genes"])
        self._zero = np.zeros(len(self.genes_))
        self.control_mean_ = {k: np.asarray(v) for k, v in eff["control_mean"].items()}
        self.global_control_ = np.mean(list(self.control_mean_.values()), axis=0)
        self.fitted_ = True
        return self

    def predict_delta(self, queries):
        return {q: self._zero for q in queries}

    def _control_mean(self, cov):
        if "__global__" in self.control_mean_:
            return self.control_mean_["__global__"]
        return self.control_mean_.get(cov, self.global_control_)


class MeanAcrossTrainingBaseline(PerturbationModel):
    """const-ae's 'mean' baseline: predict the *average training perturbation effect* (a constant nonzero
    Δ̂ = mean over training perturbations of Δ_p) for every query — distinct from MeanBaseline (Δ̂≡0)."""
    def fit(self, adata, group_key="perturbation", control_label="control", covariate_keys=None, layer=None):
        from metrics.pseudobulk import pseudobulk_effect
        eff = pseudobulk_effect(adata, group_key=group_key, control_label=control_label,
                                covariate_keys=covariate_keys, layer=layer)
        self.genes_ = np.asarray(eff["genes"])
        self.mean_delta_ = eff["delta"].mean(axis=0)
        self.control_mean_ = {k: np.asarray(v) for k, v in eff["control_mean"].items()}
        self.global_control_ = np.mean(list(self.control_mean_.values()), axis=0)
        self.fitted_ = True
        return self

    def predict_delta(self, queries):
        return {q: self.mean_delta_ for q in queries}

    def _control_mean(self, cov):
        if "__global__" in self.control_mean_:
            return self.control_mean_["__global__"]
        return self.control_mean_.get(cov, self.global_control_)
