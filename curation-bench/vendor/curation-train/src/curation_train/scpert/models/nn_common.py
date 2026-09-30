"""
Shared foundation for the native NN perturbation models (LatentAdditive / CPA / SAMS-VAE / Biolord), ported from
PerturBench into our `PerturbationModel` interface — **no PerturBench dependency**. Portable across machines: CPU and
any CUDA GPU (A100/H100/V100/consumer/Blackwell). Precision `precision="auto"` = fp32 everywhere it works, switching to
bf16 only on GPUs whose fp32 cuBLAS GEMM is unsupported (e.g. Blackwell sm_120); override with {"fp32","bf16","fp16"}.

Faithful to PerturBench's featurization + frozen recipe:
  * MLP: exact port of perturbench.modelcore.nn.mlp.MLP; VariationalEncoder: port of nn.vae (LayerNorm affine=True).
  * Featurizer: perturbation = MULTI-HOT over component genes (combos split on `sep`, control excluded);
    covariates = per-key one-hot (concatenated, with recorded per-key slices); expression = adata.X (log1p-CP10k)/layer.
  * TWO training-data modes (a model picks one):
      - "counterfactual" (LatentAdditive/DecoderOnly): input = a random matched-covariate control cell (resampled each
        epoch), target = the perturbed cell.  input --pert--> target.
      - "autoencode" (CPA/SAMS-VAE/Biolord): input = target = the cell itself (ALL cells incl. controls), latent is
        decomposed by the cell's own perturbation/covariate labels.
    INFERENCE is counterfactual for both: encode a covariate's control cells with the TARGET perturbation, average the
    predicted expression, subtract the control mean -> Δ̂.
  * Frozen recipe: Adam(lr, wd) + ReduceLROnPlateau(min, factor 0.2, patience 15, monitor val_loss) +
    EarlyStopping(val_loss, patience 50, min_epochs 5), best-val weights. Models override the optimizer set / step /
    val-loss via hooks (`_configure_optimizers`, `_train_step`, `_val_loss`); the default hooks = single-Adam MSE.
"""
from __future__ import annotations
import contextlib
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

from .base import PerturbationModel


# ---------------------------------------------------------------------------------------------------------------
# Building blocks (exact ports)
# ---------------------------------------------------------------------------------------------------------------
class MLP(nn.Module):
    """Port of perturbench.modelcore.nn.mlp.MLP: Linear(in,h) -> n_layers×[Linear,LayerNorm,ReLU,Dropout?] -> Linear(h,out)."""
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers, dropout=None,
                 norm="layer", elementwise_affine=False):
        super().__init__()
        net = nn.Sequential()
        net.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(n_layers):
            net.append(nn.Linear(hidden_dim, hidden_dim))
            if norm == "layer":
                net.append(nn.LayerNorm(hidden_dim, elementwise_affine=elementwise_affine))
            elif norm == "batch":
                net.append(nn.BatchNorm1d(hidden_dim, momentum=0.01, eps=0.001))
            net.append(nn.ReLU())
            if dropout is not None:
                net.append(nn.Dropout(dropout))
        net.append(nn.Linear(hidden_dim, output_dim))
        self.network = net

    def forward(self, x):
        return self.network(x)


class VariationalEncoder(nn.Module):
    """Port of perturbench.modelcore.nn.vae.VariationalEncoder. LayerNorms use affine=True (nn.LayerNorm default),
    unlike MLP. `var_x` output is LOG-variance; always rsamples (stochastic in train AND eval)."""
    def __init__(self, input_dim, hidden_dim, latent_dim, n_layers, dropout=None):
        super().__init__()
        net = nn.Sequential()
        net.append(nn.Linear(input_dim, hidden_dim))
        net.append(nn.LayerNorm(hidden_dim))
        net.append(nn.ReLU())
        if dropout is not None:
            net.append(nn.Dropout(dropout))
        for _ in range(n_layers):
            net.append(nn.Linear(hidden_dim, hidden_dim))
            net.append(nn.LayerNorm(hidden_dim))
            net.append(nn.ReLU())
            if dropout is not None:
                net.append(nn.Dropout(dropout))
        self.network = net
        self.mu_x = nn.Linear(hidden_dim, latent_dim)
        self.var_x = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = self.network(x)
        mu = self.mu_x(h)
        logvar = self.var_x(h)
        dist = torch.distributions.Normal(mu, torch.exp(logvar).sqrt())   # scale = exp(logvar/2)
        return dist, dist.rsample()


class BaseEncoder(nn.Module):
    """Port of perturbench.modelcore.nn.vae.BaseEncoder: MLP(in,h,h,n_layers) + linear mu/logvar heads. No sampling,
    no dropout in the MLP, LayerNorm affine=False (MLP defaults). Returns (mu, logvar)."""
    def __init__(self, input_dim, hidden_dim, latent_dim, n_layers):
        super().__init__()
        self.mlp = MLP(input_dim, hidden_dim, hidden_dim, n_layers)
        self.mu_x = nn.Linear(hidden_dim, latent_dim)
        self.var_x = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = self.mlp(x)
        return self.mu_x(h), self.var_x(h)


def gumbel_softmax_bernoulli(probs, temperature=0.5):
    """Port of perturbench.modelcore.nn.mlp.gumbel_softmax_bernoulli: straight-through relaxed-Bernoulli sample."""
    relaxed = torch.distributions.RelaxedBernoulli(temperature=temperature, probs=probs)
    soft = relaxed.rsample()
    hard = (soft > 0.5).float()
    return hard - soft.detach() + soft


def _to_dense(X):
    import scipy.sparse as sp
    return X.toarray() if sp.issparse(X) else np.asarray(X)


# ---------------------------------------------------------------------------------------------------------------
# Featurizer
# ---------------------------------------------------------------------------------------------------------------
class PerturbationFeaturizer:
    def __init__(self, group_key="perturbation", control_label="control", covariate_keys=None, sep="_"):
        self.group_key = group_key
        self.control_label = control_label
        self.covariate_keys = list(covariate_keys) if covariate_keys else []
        self.sep = sep

    def _ckey(self, cov):
        """Control-mean key matching metrics.pseudobulk: '__global__' when no covariates, else the covariate tuple."""
        return "__global__" if not self.covariate_keys else tuple(cov)

    def fit(self, adata, layer=None):
        obs = adata.obs
        self.X = _to_dense(adata.layers[layer] if layer else adata.X).astype(np.float32)   # ALL cells (dense)
        self.n_genes = self.X.shape[1]
        pert = obs[self.group_key].astype(str).values
        self.is_ctrl = pert == self.control_label

        # perturbation vocabulary (component genes of perturbed cells; control token excluded), first-seen order
        vocab = {}
        for p in pert[~self.is_ctrl]:
            for g in p.split(self.sep):
                if g != self.control_label and g not in vocab:
                    vocab[g] = len(vocab)
        self.pert_vocab = vocab
        self.n_perts = len(vocab)

        # covariate levels + per-key concatenation slices
        self.cov_levels, self.cov_slices, off = {}, {}, 0
        for k in self.covariate_keys:
            lv = {}
            for v in obs[k].astype(str).values:
                if v not in lv:
                    lv[v] = len(lv)
            self.cov_levels[k] = lv
            self.cov_slices[k] = (off, off + len(lv))
            off += len(lv)
        self.n_total_cov = off

        cov_cols = [obs[k].astype(str).values for k in self.covariate_keys]
        self.covtup_all = [tuple(col[i] for col in cov_cols) for i in range(len(obs))]

        # encode ALL cells (used by autoencode mode; perturbed subset used by counterfactual mode)
        self.pert_all = self.encode_perts(pert)
        self.cov_all = self.encode_covs(self.covtup_all)
        self.pidx = np.where(~self.is_ctrl)[0]                       # perturbed cell indices

        # control cells grouped by covariate + per-group control means (referenced by PerturbationTask.evaluate)
        self.control_X, self.control_mean_ = {}, {}
        groups = defaultdict(list)
        for i in np.where(self.is_ctrl)[0]:
            groups[self._ckey(self.covtup_all[i])].append(i)
        for ck, idxs in groups.items():
            arr = self.X[np.asarray(idxs)]
            self.control_X[ck] = arr
            self.control_mean_[ck] = arr.mean(0)
        cidx = np.where(self.is_ctrl)[0]
        self.global_control_mean_ = self.X[cidx].mean(0) if len(cidx) else self.X.mean(0)
        # Register the SAME global vector the inference path falls back to (control_mean()) under an explicit key, so
        # that when a covariate group is missing the metric's truth and the model's prediction subtract an identical
        # baseline (it cancels). Never collides with a real covariate key (which is a tuple, not this string).
        self.control_mean_["__global__"] = self.global_control_mean_
        return self

    def encode_perts(self, labels):
        M = np.zeros((len(labels), self.n_perts), np.float32)
        for r, p in enumerate(labels):
            for g in str(p).split(self.sep):
                j = self.pert_vocab.get(g)
                if j is not None:
                    M[r, j] = 1.0
        return M

    def encode_covs(self, cov_tuples):
        if self.n_total_cov == 0:
            return np.zeros((len(cov_tuples), 0), np.float32)
        M = np.zeros((len(cov_tuples), self.n_total_cov), np.float32)
        for r, cov in enumerate(cov_tuples):
            for ki, k in enumerate(self.covariate_keys):
                j = self.cov_levels[k].get(str(cov[ki]))
                if j is not None:
                    M[r, self.cov_slices[k][0] + j] = 1.0
        return M

    def controls_for(self, cov, n=None, rng=None):
        pool = self.control_X.get(self._ckey(cov))
        if pool is None:
            pool = np.concatenate(list(self.control_X.values()), 0) if self.control_X else None
        if pool is None:
            return None
        if n is None or n >= len(pool):
            return pool
        rng = rng or np.random
        return pool[rng.choice(len(pool), size=n, replace=False)]

    def control_mean(self, cov):
        return self.control_mean_.get(self._ckey(cov), self.global_control_mean_)

    def encode_adata(self, adata, layer=None):
        """Encode the PERTURBED cells of another split (e.g. the pre-split `val`) with THIS (train-fit) vocab.
        Returns (X, pert_multihot, cov_onehot, covtuples) for early-stopping / eval on a held-out split."""
        obs = adata.obs
        X = _to_dense(adata.layers[layer] if layer else adata.X).astype(np.float32)
        pert = obs[self.group_key].astype(str).values
        keep = np.where(pert != self.control_label)[0]
        cov_cols = [obs[k].astype(str).values for k in self.covariate_keys]
        covtup = [tuple(col[i] for col in cov_cols) for i in keep]
        return X[keep], self.encode_perts(pert[keep]), self.encode_covs(covtup), covtup


# ---------------------------------------------------------------------------------------------------------------
# NN base model
# ---------------------------------------------------------------------------------------------------------------
class NNPerturbationModel(PerturbationModel):
    """Base for ported NN models. Subclass sets `_build_net`, `_forward`, and (optionally) the training hooks
    `_configure_optimizers` / `_train_step` / `_val_loss`, plus `training_mode`."""

    max_epochs = 400
    min_epochs = 5
    early_stop_patience = 50
    lr = 1e-3
    wd = 1e-5
    sched_factor = 0.2
    sched_patience = 15
    batch_size = 4000
    n_infer_controls = 500
    seed = 245
    precision = "auto"
    training_mode = "counterfactual"     # or "autoencode"

    def __init__(self, device=None, **hp):
        super().__init__()
        for k, v in hp.items():
            setattr(self, k, v)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._amp_enabled, self._amp_dtype, self._use_scaler = self._resolve_precision()

    def __setstate__(self, state):
        # curation-bench: model.pkl is written by the trainer (net moved to CPU) and reloaded in a
        # SEPARATE eval process. Plain pickle has no map_location, so re-resolve the device to whatever
        # GPU the eval stage sees, move the net there, and recompute the AMP context for it.
        self.__dict__.update(state)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if getattr(self, "net", None) is not None:
            self.net.to(self.device)
        try:
            self._amp_enabled, self._amp_dtype, self._use_scaler = self._resolve_precision()
        except Exception:
            pass

    # ---- precision ----
    def _resolve_precision(self):
        p = str(self.precision).lower()
        if self.device != "cuda" or p == "fp32":
            return False, None, False
        if p == "bf16":
            return (True, torch.bfloat16, False) if torch.cuda.is_bf16_supported() else (False, None, False)
        if p == "fp16":
            return True, torch.float16, True
        major = torch.cuda.get_device_capability(0)[0]
        if major >= 12 and torch.cuda.is_bf16_supported():           # Blackwell sm_120: fp32 GEMM unsupported
            return True, torch.bfloat16, False
        return False, None, False

    def _amp_ctx(self):
        return torch.autocast(device_type="cuda", dtype=self._amp_dtype) if self._amp_enabled \
            else contextlib.nullcontext()

    # ---- subclass hooks ----
    def _build_net(self, n_genes, n_perts, n_total_cov):
        raise NotImplementedError

    def _forward(self, x_in, pert, cov):
        """Predict perturbed expression from `x_in` (control cells at inference) + target pert/cov. Used for inference
        and (by default) training. (B,G),(B,n_perts),(B,n_total_cov) -> (B,G)."""
        raise NotImplementedError

    def _configure_optimizers(self):
        """Return a list of (optimizer, lr_scheduler_or_None). Default: one Adam + ReduceLROnPlateau."""
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min",
                                                           factor=self.sched_factor, patience=self.sched_patience)
        return [(opt, sched)]

    def _batch_loss(self, x_in, pert, cov, x_tgt):
        """Scalar training loss for a batch (called inside autocast). Default: mean MSE(forward, target).
        Override for ELBO / penalty losses (SAMS-VAE, Biolord)."""
        return F.mse_loss(self._forward(x_in, pert, cov).float(), x_tgt)

    def _train_step(self, x_in, pert, cov, x_tgt, opts, batch_idx, epoch):
        """One optimizer update on a batch. Default: single-optimizer via `_batch_loss`."""
        opt, _ = opts[0]
        opt.zero_grad()
        with self._amp_ctx():
            loss = self._batch_loss(x_in, pert, cov, x_tgt)
        if self._use_scaler:
            self._scaler.scale(loss).backward(); self._scaler.step(opt); self._scaler.update()
        else:
            loss.backward(); opt.step()
        return None                          # Fix #2: caller discards this; float() forced a per-batch CUDA sync

    def _val_loss(self, x_in, pert, cov, x_tgt):
        """(weighted_loss, weight) for a val batch; base averages sum(weighted)/sum(weight). Default: summed MSE."""
        with self._amp_ctx():
            pred = self._forward(x_in, pert, cov)
        return F.mse_loss(pred.float(), x_tgt, reduction="sum").item(), x_tgt.numel()

    # ---- fit (shared scaffolding: featurize, mode-specific data, epoch loop, early stop) ----
    def fit(self, adata, group_key="perturbation", control_label="control", covariate_keys=None, layer=None,
            val_adata=None):
        """Train under the frozen recipe. Early stopping uses ONLY the dataset's PRE-SPLIT `val` set (`val_adata`,
        passed by PerturbationTask/run_baseline) — never a slice of the (curated) train. `val_adata` is REQUIRED."""
        self.feat = PerturbationFeaturizer(group_key, control_label, covariate_keys).fit(adata, layer)
        self.genes_ = np.asarray(adata.var_names)
        self.control_mean_ = self.feat.control_mean_
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = self.device
        self.net = self._build_net(self.feat.n_genes, self.feat.n_perts, self.feat.n_total_cov).to(dev)
        try:                                                         # new API (torch>=2.3); fall back for older torch
            self._scaler = torch.amp.GradScaler("cuda", enabled=self._use_scaler)
        except (AttributeError, TypeError):
            self._scaler = torch.cuda.amp.GradScaler(enabled=self._use_scaler)
        counterfactual = (self.training_mode != "autoencode")

        # Fix #1: keep the FIXED train tensors resident on `stage` (= `dev` when they comfortably fit) so the epoch
        # loop gathers on-device and the per-batch `.to(dev)` at the train/val steps become no-ops. When the train
        # matrix is too large to hold on the GPU alongside the model (e.g. jiang24 ~70GB), `stage` falls back to
        # "cpu" and the `.to(dev)` at the steps performs the original per-batch copy. SAME values either way
        # (bit-for-bit identical) — only the residency/transfer location differs.
        stage = dev
        if dev != "cpu":
            data_bytes = self.feat.X.nbytes + self.feat.pert_all.nbytes + self.feat.cov_all.nbytes
            if counterfactual and self.feat.control_X:               # cov_pool + all_ctrl (unused in autoencode mode)
                data_bytes += 2 * sum(a.nbytes for a in self.feat.control_X.values())
            free = torch.cuda.mem_get_info()[0]
            if not (data_bytes < 0.7 * free and free - data_bytes > 15e9):
                stage = "cpu"
                warnings.warn(f"NN fit: train tensors ({data_bytes/1e9:.1f} GB) do not comfortably fit on the GPU "
                              f"({free/1e9:.1f} GB free); keeping them CPU-resident with per-batch transfer (safe, "
                              f"same result, no on-GPU speedup for this dataset).", RuntimeWarning)
        Xall = torch.as_tensor(self.feat.X).to(stage)                # train cells (resident on `stage`)
        Pall = torch.as_tensor(self.feat.pert_all).to(stage)
        Call = torch.as_tensor(self.feat.cov_all).to(stage)
        cov_pool = {ck: torch.as_tensor(a).to(stage) for ck, a in self.feat.control_X.items()}  # train controls (pool)
        all_ctrl = torch.as_tensor(np.concatenate(list(self.feat.control_X.values()), 0)).to(stage) \
            if self.feat.control_X else torch.zeros((1, self.feat.n_genes), device=stage)

        def batch_inputs(Xsrc, covtup_src, rows):
            """(x_in, x_tgt): counterfactual -> (random matched TRAIN control, cell); autoencode -> (cell, cell)."""
            tgt = Xsrc[rows]
            if not counterfactual:
                return tgt, tgt
            x_in = torch.empty((len(rows), self.feat.n_genes), device=stage)   # Fix #1: gather on the staging device
            by = defaultdict(list)
            for pos, r in enumerate(rows):
                by[self.feat._ckey(covtup_src[r])].append(pos)
            for ck, poss in by.items():
                pool = cov_pool.get(ck, all_ctrl)
                x_in[poss] = pool[rng.integers(0, len(pool), size=len(poss))]
            return x_in, tgt

        # TRAIN = perturbed cells of the (curated) train; EARLY-STOP strictly on the dataset's PRE-SPLIT val.
        # We deliberately do NOT hold out a slice of the train for validation — only the held-out val is used.
        if val_adata is None:
            raise ValueError(
                "NN baselines require the dataset's pre-split `val` set for early stopping. Pass it via "
                "`PerturbationTask.fit(model, train, adata_val=val)` (run_baseline.py does this automatically). "
                "A slice of the train set is never used for validation.")
        Xv, Pv, Cv, covtup_v = self.feat.encode_adata(val_adata, layer)     # val perturbed cells, train vocab
        val_src = (torch.as_tensor(Xv).to(stage), torch.as_tensor(Pv).to(stage), torch.as_tensor(Cv).to(stage),
                   covtup_v, np.arange(len(Xv)))                                # Fix #1: val tensors on `stage`
        tr_idx = self.feat.pidx
        tr_src = (Xall, Pall, Call, self.feat.covtup_all, tr_idx)

        opts = self._configure_optimizers()
        best_val, best_state, bad, best_epoch = float("inf"), None, 0, -1
        for epoch in range(self.max_epochs):
            self.net.train()
            Xs, Ps, Cs, cts, idxs = tr_src
            order = rng.permutation(idxs)
            for bi, s in enumerate(range(0, len(order), self.batch_size)):
                rows = order[s:s + self.batch_size]
                x_in, x_tgt = batch_inputs(Xs, cts, rows)
                self._train_step(x_in.to(dev), Ps[rows].to(dev), Cs[rows].to(dev), x_tgt.to(dev), opts, bi, epoch)
                #                 ^ Fix #1: no-op when `stage`==`dev` (resident); the original H2D copy when CPU-staged
            # validation (early-stop signal) on the pre-split val
            self.net.eval()
            Xs, Ps, Cs, cts, idxs = val_src
            tot, wsum = 0.0, 0
            with torch.no_grad():
                for s in range(0, len(idxs), self.batch_size):
                    rows = idxs[s:s + self.batch_size]
                    x_in, x_tgt = batch_inputs(Xs, cts, rows)
                    wl, w = self._val_loss(x_in.to(dev), Ps[rows].to(dev), Cs[rows].to(dev), x_tgt.to(dev))
                    #                      ^ Fix #1: no-op when GPU-resident; original H2D copy when CPU-staged
                    tot += wl; wsum += w
            vloss = tot / max(wsum, 1)
            for _, sched in opts:
                if sched is not None:
                    sched.step(vloss)
            # Bug 2 fix + finiteness guard: `best_state is None` force-registers the first VALIDATED epoch (neutralizing
            # the inf sentinel, whose `inf - 1e-4*abs(inf) = inf - inf = NaN` would make `vloss < NaN` always False), and
            # np.isfinite skips a non-finite epoch-0 vloss — otherwise best_val would LOCK to inf/NaN (RHS stays NaN) and
            # no later finite epoch could ever beat it, silently keeping the ~untrained epoch-0 weights + best_val_=NaN.
            # A non-finite LATER epoch is harmlessly ignored once a finite best is registered.
            if np.isfinite(vloss) and (best_state is None or vloss < best_val - 1e-4 * abs(best_val)):
                best_val, best_state, bad, best_epoch = vloss, {k: v.detach().cpu().clone()
                                                                for k, v in self.net.state_dict().items()}, 0, epoch
            else:
                bad += 1
                if bad >= self.early_stop_patience and epoch + 1 >= self.min_epochs:
                    break
        self.epochs_trained_, self.best_epoch_, self.best_val_ = epoch + 1, best_epoch, best_val
        if best_state is not None:
            self.net.load_state_dict(best_state)
            print(f"[{type(self).__name__}] fit: {epoch + 1} epochs run, best-val {best_val:.5f} "
                  f"@ epoch {best_epoch} (best-val weights loaded)")
        else:
            warnings.warn(f"[{type(self).__name__}] fit: NO finite validation loss in any of {epoch + 1} epochs — kept "
                          f"last-epoch weights (likely NaN/inf instability; check precision). This run is unreliable.",
                          RuntimeWarning)
        self.net.eval()
        self.fitted_ = True
        return self

    # ---- inference (counterfactual, shared by all models) ----
    def _control_mean(self, cov):
        return self.feat.control_mean(cov)

    def predict_delta(self, queries):
        rng = np.random.default_rng(self.seed)
        out = {}
        with torch.no_grad():
            for q in queries:
                pert, cov = self._split_key(q)
                ctrl_np = self.feat.controls_for(cov, n=self.n_infer_controls, rng=rng)
                if ctrl_np is None:
                    out[q] = np.zeros(self.feat.n_genes, np.float32); continue
                B = len(ctrl_np)
                ctrl = torch.as_tensor(ctrl_np).to(self.device)
                pert_t = torch.as_tensor(np.tile(self.feat.encode_perts([self._join(pert)]), (B, 1))).to(self.device)
                cov_t = torch.as_tensor(np.tile(self.feat.encode_covs([cov]), (B, 1))).to(self.device)
                with self._amp_ctx():
                    pred = self._forward(ctrl, pert_t, cov_t).float()
                out[q] = pred.mean(0).cpu().numpy() - self.feat.control_mean(cov)
        return out

    @staticmethod
    def _join(pert):
        return pert if isinstance(pert, str) else "_".join(pert)
