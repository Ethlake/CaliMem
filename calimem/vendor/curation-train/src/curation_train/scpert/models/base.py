"""
Fixed-model interface for the single-cell perturbation-prediction data-curation task.

The task freezes the model + recipe + eval; the agent only curates the training data. A model therefore needs a
minimal, uniform contract:

    model.fit(adata_train, group_key, control_label, covariate_keys, layer)
    model.predict_delta(queries) -> {key: Δ̂ vector}        # predicted control-referenced effect
    model.predict(queries)       -> {key: ŷ vector}         # predicted mean expression  (= control + Δ̂)

A `query` is a perturbation label (combo joined by '_') optionally paired with a covariate tuple matching
`covariate_keys` (e.g. ('IFNG',) or ('mcf7','IFNG')). `key` is the query, used to align predictions with truth.

`PerturbationTask` wires a model to the unified dataset format: it builds the held-out truth with
metrics.pseudobulk and scores predictions with metrics.compute_metrics, so every model is evaluated identically.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import warnings
import numpy as np


def parse_combo(pert, sep="_"):
    return [] if pert == "control" else pert.split(sep)


class PerturbationModel(ABC):
    """Predicts a perturbation's control-referenced effect Δ (and hence mean expression)."""

    def __init__(self):
        self.genes_ = None
        self.fitted_ = False

    @abstractmethod
    def fit(self, adata, group_key="perturbation", control_label="control",
            covariate_keys=None, layer=None):
        ...

    @abstractmethod
    def predict_delta(self, queries):
        """queries: list of perturbation labels or (pert, *covariate) tuples -> {key: Δ̂ (G,)}."""
        ...

    def predict(self, queries):
        """Mean expression = matched control mean + predicted Δ̂."""
        deltas = self.predict_delta(queries)
        out = {}
        for k, d in deltas.items():
            pert, cov = self._split_key(k)
            out[k] = self._control_mean(cov) + d
        return out

    # --- helpers shared by concrete models ---
    def _split_key(self, key):
        if isinstance(key, tuple):
            return key[0], tuple(key[1:])
        return key, ()

    def _control_mean(self, cov):
        raise NotImplementedError


class PerturbationTask:
    """
    Wires a model to the unified dataset format and the metrics. Defines the held-out truth from the test split,
    fits the model on the curated train cells, predicts the held-out (perturbation × covariate) effects, and scores.
    """
    def __init__(self, group_key="perturbation", control_label="control",
                 covariate_keys=None, layer=None, min_cells=0):
        self.group_key = group_key
        self.control_label = control_label
        self.covariate_keys = list(covariate_keys) if covariate_keys else None
        self.layer = layer
        self.min_cells = min_cells

    def _effects(self, adata, control_mean=None):
        from metrics.pseudobulk import pseudobulk_effect
        return pseudobulk_effect(adata, group_key=self.group_key, control_label=self.control_label,
                                 covariate_keys=self.covariate_keys, layer=self.layer,
                                 min_cells=self.min_cells, control_mean=control_mean)

    def fit(self, model, adata_train, adata_val=None):
        """Fit on the (curated) train. `adata_val` = the dataset's fixed val split; passed to models whose `fit`
        accepts `val_adata` (the NN baselines, which early-stop on it). Closed-form models ignore it."""
        import inspect
        kw = dict(group_key=self.group_key, control_label=self.control_label,
                  covariate_keys=self.covariate_keys, layer=self.layer)
        if adata_val is not None and "val_adata" in inspect.signature(model.fit).parameters:
            kw["val_adata"] = adata_val
        model.fit(adata_train, **kw)
        return model

    def evaluate(self, model, adata_test, k_deg=20, rank_distances=("rmse", "cosine"), deg_from=None,
                 control_source="train"):
        """
        Build truth Δ from adata_test, predict the same keys, score. `deg_from` (an AnnData, e.g. the test set)
        optionally supplies Wilcoxon DEG sets for metric 5; otherwise top-k-|Δ| is used.

        control_source: which control mean the effect Δ is referenced to (affects EVERY effect-based metric, not just
          cosine — they all run on the same control-referenced P/T):
            'train' (default) — the model's train-derived control_mean_ anchors BOTH truth and prediction (shared,
                     lower-variance baseline; the only option for norman19, whose test split has no controls).
            'test'  — re-anchor BOTH truth and prediction on the EVAL split's own per-covariate controls. Since
                     Δ = expr − C, switching the shared baseline shifts P and T by the SAME (train_ctrl − test_ctrl)
                     per covariate (so a perfect prediction still scores cosine 1). Per-context fallback to train
                     where the eval split lacks controls.
        Returns (metrics_dict, detail) where detail has aligned keys/P/T.
        """
        from metrics.pseudobulk import align_effects, compute_de_ranking, control_means, _covkey
        from metrics import compute_metrics

        control_mean = getattr(model, "control_mean_", None)   # model's train-derived per-covariate control means
        truth = self._effects(adata_test, control_mean=control_mean)
        true_delta = {k: truth["delta"][i] for i, k in enumerate(truth["keys"])}
        preds = model.predict_delta(list(true_delta.keys()))
        keys, P, T = align_effects(preds, true_delta)

        if control_source == "test":
            # Re-anchor BOTH sides on the eval split's own controls: Δ_test = Δ_train + (train_ctrl − test_ctrl),
            # the SAME shift on P and T per covariate. Falls back to train per-context where test controls are absent.
            test_ctrl = control_means(adata_test, self.group_key, self.control_label, self.covariate_keys, self.layer)
            train_ctrl = control_mean or {}
            # A model that stores ONLY a global control mean (e.g. GEARS, which ignores covariates) has no
            # per-covariate keys, so the per-context lookup below would miss on EVERY key and silently keep the
            # (agent-controllable) TRAIN control — reopening the common-mode exploit. Detect that and re-anchor on
            # the eval split's GLOBAL control instead, so the shared baseline is the fixed test control, not train.
            model_global_only = set(train_ctrl) == {"__global__"}
            if model_global_only:
                test_ctrl = control_means(adata_test, self.group_key, self.control_label, None, self.layer)
            n_keep = 0
            for i, key in enumerate(keys):
                ck = "__global__" if model_global_only else (_covkey(key[1:]) if isinstance(key, tuple) else "__global__")
                tr, te = train_ctrl.get(ck), test_ctrl.get(ck)
                if tr is not None and te is not None:
                    shift = np.asarray(tr) - np.asarray(te)
                    P[i] = P[i] + shift
                    T[i] = T[i] + shift
                else:
                    n_keep += 1
            if n_keep:
                warnings.warn(f"control_source='test': {n_keep}/{len(keys)} perturbations had no eval-split control "
                              f"for their context; kept the train control for those.", RuntimeWarning)

        # DE ranking (GEARS t-test convention) drives deg_recovery / recall@k / pearson_delta_de. Needs controls;
        # held-out test splits often lack them, so use `deg_from` (e.g. the full dataset). Falls back to top-k-|Δ|.
        true_deg = None
        has_ctrl = deg_from is not None and \
            (deg_from.obs[self.group_key].astype(str) == self.control_label).any()
        if deg_from is not None and self.covariate_keys is None and has_ctrl:
            rank = compute_de_ranking(deg_from, group_key=self.group_key,
                                      control_label=self.control_label, layer=self.layer)
            true_deg = [rank.get(k if isinstance(k, str) else k[0], np.array([], dtype=int)) for k in keys]

        res = compute_metrics(P, T, k_deg=k_deg, true_deg=true_deg, rank_distances=rank_distances)
        return res, dict(keys=keys, P=P, T=T, genes=truth["genes"])
