"""The two ESM-2 baselines: a linear head and a trained MLP head.

Both consume mean-pooled ESM-2 embeddings of the mutated sequence. This is the family
ProteinGym's supervised benchmark is built on -- Notin et al. compare "embeddings + Ridge"
and "embeddings + Random Forest" against their own ProteinNPT, using MSA Transformer, ESM-1v
and Tranception embeddings. This package uses ESM-2, which is the same idea with a newer and
much smaller checkpoint.

**The checkpoint is frozen and never fine-tuned.** Only the head is fitted on the curated
variants. That is what keeps these honest instruments for a *curation* benchmark: if the
encoder were tuned on the agent's rows, a score difference would conflate data quality with
how much the encoder moved.

Source. Lin, Akin, Rao, Hie et al., "Evolutionary-scale prediction of atomic-level protein
structure with a language model", *Science* 379:1123-1130 (2023),
doi:10.1126/science.ade2574 -- ESM-2.
Notin, Kollasch, Ritter et al., "ProteinNPT: Improving protein property prediction and design
with non-parametric transformers", *NeurIPS 2023* -- the supervised benchmark these baselines
come from.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ._features import ESM2Embedder
from ._torch import (FROZEN_BACKEND_STATE, deterministic_session, device_fingerprint,
                     init_weights, minibatches, require_torch, resolve_device)
from .base import VariantEffectModel, VariantInput


class _ESMBased(VariantEffectModel):
    uses_plm = True

    #: The frozen checkpoint, pinned to a commit. Duplicated from configs/models.json ON PURPOSE:
    #: the CLI passes these explicitly, but the Python API lets a caller write `ESM2Ridge()` with
    #: no arguments, and that path must land on the same recipe. The acceptance suite asserts the
    #: two agree -- it caught this default being `None`, which would have silently unpinned the
    #: checkpoint and used a different cache partition for anyone using the API directly.
    DEFAULT_CHECKPOINT = "facebook/esm2_t12_35M_UR50D"
    DEFAULT_REVISION = "6fbf070e65b0b7291e7bbcd451118c216cff79d8"

    def __init__(self, *, checkpoint: str = DEFAULT_CHECKPOINT,
                 checkpoint_revision: str | None = DEFAULT_REVISION,
                 device: str | None = None, embed_batch_size: int = 32, **kwargs) -> None:
        super().__init__(**kwargs)
        self.checkpoint = checkpoint
        self.checkpoint_revision = checkpoint_revision
        self.device_requested = device
        self.embed_batch_size = int(embed_batch_size)
        self._embedder = ESM2Embedder(checkpoint, device=device, batch_size=embed_batch_size,
                                      revision=checkpoint_revision)

    def _embed(self, variants: VariantInput) -> np.ndarray:
        return self._embedder.embed(variants.mutated_sequence)

    def parameters(self) -> dict:
        # Report where the EMBEDDINGS came from, separately from where the head ran. For
        # `esm2_ridge` the head is scikit-learn and always CPU, so without this an
        # `--device cuda` run would record `device: cpu` and no fingerprint at all -- which is
        # exactly the audit trail a device-specific number must not be missing.
        used = getattr(self._embedder, "device_", None)
        return {
            **super().parameters(),
            "checkpoint": self.checkpoint,
            "checkpoint_revision_pinned": self.checkpoint_revision,
            "checkpoint_revision_used": getattr(self._embedder, "resolved_revision_", None),
            "embedding_dim": getattr(self, "dim_", None),
            "embedding_device_requested": self.device_requested or "cpu",
            # None when every sequence was served from cache and no model was ever loaded.
            # The hit/miss counts below say which case this is.
            "embedding_device_used": str(used) if used is not None else None,
            "embedding_device_fingerprint": device_fingerprint(used),
            "embedding_cache_hits": getattr(self._embedder, "n_cache_hits_", None),
            "embedding_vectors_sha256": getattr(self._embedder, "vectors_sha256_", None),
            "embedding_cache_misses": getattr(self._embedder, "n_cache_misses_", None),
            "embedding_cache_partition": self._embedder.device_kind(),
        }


class ESM2Ridge(_ESMBased):
    """Frozen ESM-2 embeddings + ridge regression. ProteinGym's core supervised baseline."""

    name = "esm2_ridge"
    mechanism = "ridge on frozen ESM-2 mean-pooled embeddings"

    def __init__(self, *, alpha: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = float(alpha)

    def fit(self, variants: VariantInput, scores: np.ndarray) -> "ESM2Ridge":
        X = self._embed(variants)
        self.dim_ = int(X.shape[1])
        # Standardize on the TRAINING rows and reuse those statistics at predict time. Fitting
        # the scaler on the query would leak query statistics into its own prediction.
        self.scaler_ = StandardScaler().fit(X)
        self.estimator_ = Ridge(alpha=self.alpha).fit(
            self.scaler_.transform(X), np.asarray(scores, dtype=float)
        )
        self.fitted_ = True
        return self

    def predict(self, variants: VariantInput) -> np.ndarray:
        self._require_fitted()
        X = self.scaler_.transform(self._embed(variants))
        return self.estimator_.predict(X).astype(np.float64)

    def parameters(self) -> dict:
        return {**super().parameters(), "alpha": self.alpha}


class ESM2MLP(_ESMBased):
    """Frozen ESM-2 embeddings + a trained MLP head.

    The deep counterpart to `esm2_ridge`: same representation, non-linear head. It responds to
    a curation through a different channel -- a linear head can only re-weight directions in
    embedding space, while the MLP can carve regions of it, so the two disagree in ways that
    are informative about what a curation actually changed.

    No dropout: `train()` and `eval()` then agree exactly, which removes one source of
    run-to-run difference in a benchmark whose whole premise is byte-identical refits.
    """

    name = "esm2_mlp"
    mechanism = "MLP head on frozen ESM-2 mean-pooled embeddings"

    def __init__(self, *, hidden: int = 256, n_layers: int = 2, epochs: int = 100,
                 batch_size: int = 128, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4, **kwargs) -> None:
        super().__init__(**kwargs)
        self.hidden = int(hidden)
        self.n_layers = int(n_layers)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)

    def _build(self, dim: int):
        torch = require_torch()
        from torch import nn

        widths = [dim] + [self.hidden] * self.n_layers
        layers: list = []
        for i in range(len(widths) - 1):
            layers += [nn.Linear(widths[i], widths[i + 1]), nn.LayerNorm(widths[i + 1]), nn.SiLU()]
        layers.append(nn.Linear(widths[-1], 1))
        return nn.Sequential(*layers)

    def fit(self, variants: VariantInput, scores: np.ndarray) -> "ESM2MLP":
        torch = require_torch()
        X = self._embed(variants)
        self.dim_ = int(X.shape[1])
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X).astype(np.float32)
        y = np.asarray(scores, dtype=np.float32)
        # Standardize the target too, and invert at predict time. DMS scores have wildly
        # different scales across assays (this package ships ranges from ~1.4 to ~8.6 wide);
        # a fixed learning rate cannot serve all of them otherwise.
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std()) or 1.0
        yz = (y - self.y_mean_) / self.y_std_

        self.device_ = resolve_device(self.device_requested)
        with deterministic_session(self.seed):
            self.module_ = self._build(self.dim_)
            # Initialise on CPU, THEN move: a CPU generator cannot seed CUDA tensors, and this
            # order makes both devices start from identical weights.
            init_weights(self.module_, self.seed + 1)
            self.module_.to(self.device_)
            optimizer = torch.optim.AdamW(self.module_.parameters(), lr=self.learning_rate,
                                          weight_decay=self.weight_decay)
            generator = torch.Generator().manual_seed(self.seed + 2)
            tx = torch.from_numpy(Z)
            ty = torch.from_numpy(yz).unsqueeze(1)
            self.history_ = []
            self.module_.train()
            for _ in range(self.epochs):
                total, seen = 0.0, 0
                for index in minibatches(len(Z), self.batch_size, generator):
                    xb = tx[index].to(self.device_)
                    yb = ty[index].to(self.device_)
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.mse_loss(self.module_(xb), yb)
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * len(index)
                    seen += len(index)
                self.history_.append(total / max(seen, 1))
            self.module_.eval()
        self.fitted_ = True
        return self

    def predict(self, variants: VariantInput) -> np.ndarray:
        torch = require_torch()
        self._require_fitted()
        Z = self.scaler_.transform(self._embed(variants)).astype(np.float32)
        out = []
        self.module_.eval()
        with torch.no_grad():
            for start in range(0, len(Z), 4096):
                xb = torch.from_numpy(Z[start : start + 4096]).to(self.device_)
                out.append(self.module_(xb).squeeze(1).cpu().numpy())
        return (np.concatenate(out) * self.y_std_ + self.y_mean_).astype(np.float64)

    def parameters(self) -> dict:
        device = getattr(self, "device_", None)
        return {
            **super().parameters(),
            "hidden": self.hidden, "n_layers": self.n_layers, "epochs": self.epochs,
            "batch_size": self.batch_size, "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "device": str(device) if device is not None else (self.device_requested or "cpu"),
            "device_is_frozen_default": str(device or "cpu") == "cpu",
            "device_fingerprint": device_fingerprint(device),
            "backend_state": dict(FROZEN_BACKEND_STATE),
            "final_train_loss": self.history_[-1] if getattr(self, "history_", None) else None,
        }
