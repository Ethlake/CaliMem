"""The two deep baselines: a CNN over sequence, and a head on frozen DNABERT-6 embeddings.

`seq_cnn` reimplements the convolutional regulatory-sequence classifier that DeepSEA (Zhou &
Troyanskaya, *Nature Methods* 12:931-934, 2015) and Basset (Kelley et al., *Genome Research*
26:990-999, 2016) established for this exact input -- a one-hot genomic window in, a functional
call out -- at the scale these datasets support. It is the from-scratch reference point: no
pretraining, no outside sequence knowledge, only the ~11,000 labelled windows it is given.

`dnabert_logistic` is the frozen-DNA-language-model probe. Embed the window with a pretrained
model, fit a linear head on the embedding, change nothing else. That is the protocol BEND
(Marin et al., 2023) uses to compare DNA language models, and DNABERT (Ji et al.,
*Bioinformatics* 37:2112-2120, 2021) is one of the models BEND compares. The checkpoint is
FROZEN and never fine-tuned, so an agent's curation moves the head and nothing else.

WHY NOT ENFORMER / BORZOI / DeepSEA-pretrained
-----------------------------------------------
The scorecard names them, and they are the state of the art for this task. They are not shipped,
for a reason worth stating rather than hiding: they are *track* models. They predict thousands
of epigenomic tracks from sequence, and variant effect is read out as a ref/alt delta across
those tracks. Using one here would mean shipping a multi-gigabyte pretrained predictor, and --
more importantly -- the thing an agent would be curating is the *head fitted on delta scores*,
not the model. The delta scores themselves are frozen upstream and unaffected by curation, so
most of the pipeline would sit outside the benchmark's control. A frozen-embedding probe keeps
the whole scored path inside the package.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ._features import DNABertEmbedder, onehot
from ._torch import (FROZEN_BACKEND_STATE, deterministic_session, device_fingerprint,
                     init_weights, minibatches, require_torch, resolve_device)
from .base import VariantEffectClassifier, VariantInput


class SequenceCNN(VariantEffectClassifier):
    """1D CNN over the one-hot window, trained from scratch. DeepSEA/Basset family."""

    name = "seq_cnn"
    mechanism = "1D CNN over the one-hot 501 bp window (DeepSEA/Basset family)"

    def __init__(self, *, channels: int = 128, kernel_size: int = 11, n_blocks: int = 3,
                 pool: int = 4, epochs: int = 40, batch_size: int = 64,
                 learning_rate: float = 1e-3, weight_decay: float = 1e-4,
                 device: str | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.n_blocks = int(n_blocks)
        self.pool = int(pool)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.device_requested = device

    def _build(self):
        from torch import nn

        layers: list = []
        in_ch = 4
        for _ in range(self.n_blocks):
            layers += [
                nn.Conv1d(in_ch, self.channels, self.kernel_size,
                          padding=self.kernel_size // 2),
                # GroupNorm(1, C) is LayerNorm over (C, L): batch-size independent, so the
                # result cannot depend on how the minibatches happened to be composed.
                nn.GroupNorm(1, self.channels),
                nn.ReLU(),
                nn.MaxPool1d(self.pool),
            ]
            in_ch = self.channels
        layers += [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(self.channels, 1)]
        return nn.Sequential(*layers)

    def fit(self, variants: VariantInput, labels: np.ndarray) -> "SequenceCNN":
        torch = require_torch()
        X = onehot(variants.sequence)
        y = np.asarray(labels, dtype=np.float32)
        # Positive-class weighting in the loss, from the TRAINING labels only. These datasets
        # run 6-20% positive; without it the optimiser's cheapest move is to predict the
        # majority class everywhere, which the scorer would then report as a constant.
        pos = float(y.sum())
        self.pos_weight_ = float((len(y) - pos) / pos) if pos > 0 else 1.0

        self.device_ = resolve_device(self.device_requested)
        with deterministic_session(self.seed):
            self.module_ = self._build()
            # Initialise on CPU, THEN move: a CPU generator cannot seed CUDA tensors, and this
            # order makes both devices start from identical weights.
            init_weights(self.module_, self.seed + 1)
            self.module_.to(self.device_)
            opt = torch.optim.AdamW(self.module_.parameters(), lr=self.learning_rate,
                                    weight_decay=self.weight_decay)
            gen = torch.Generator().manual_seed(self.seed + 2)
            tx = torch.from_numpy(X)
            ty = torch.from_numpy(y).unsqueeze(1)
            pw = torch.tensor([self.pos_weight_], device=self.device_)
            self.history_ = []
            self.module_.train()
            for _ in range(self.epochs):
                total, seen = 0.0, 0
                for idx in minibatches(len(X), self.batch_size, gen):
                    xb = tx[idx].to(self.device_)
                    yb = ty[idx].to(self.device_)
                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        self.module_(xb), yb, pos_weight=pw)
                    loss.backward()
                    opt.step()
                    total += float(loss.detach()) * len(idx)
                    seen += len(idx)
                self.history_.append(total / max(seen, 1))
            self.module_.eval()
        self.fitted_ = True
        return self

    def predict_proba(self, variants: VariantInput) -> np.ndarray:
        torch = require_torch()
        self._require_fitted()
        X = onehot(variants.sequence)
        out = []
        self.module_.eval()
        with torch.no_grad():
            for start in range(0, len(X), 256):
                xb = torch.from_numpy(X[start : start + 256]).to(self.device_)
                out.append(torch.sigmoid(self.module_(xb)).squeeze(1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def parameters(self) -> dict:
        device = getattr(self, "device_", None)
        return {
            **super().parameters(),
            "channels": self.channels, "kernel_size": self.kernel_size,
            "n_blocks": self.n_blocks, "pool": self.pool, "epochs": self.epochs,
            "batch_size": self.batch_size, "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "pos_weight": getattr(self, "pos_weight_", None),
            "device": str(device) if device is not None else (self.device_requested or "cpu"),
            "device_fingerprint": device_fingerprint(device),
            "backend_state": dict(FROZEN_BACKEND_STATE),
            "final_train_loss": self.history_[-1] if getattr(self, "history_", None) else None,
        }


class DNABertLogistic(VariantEffectClassifier):
    """Logistic head on frozen DNABERT-6 embeddings. BEND's frozen-DNA-LM protocol."""

    name = "dnabert_logistic"
    mechanism = "logistic regression on frozen mean-pooled DNABERT-6 embeddings"
    uses_plm = True

    DEFAULT_CHECKPOINT = "zhihan1996/DNA_bert_6"

    def __init__(self, *, checkpoint: str = DEFAULT_CHECKPOINT,
                 checkpoint_revision: str | None = None, C: float = 1.0,
                 embed_batch_size: int = 16, device: str | None = None,
                 class_weight: str | None = "balanced", **kwargs) -> None:
        super().__init__(**kwargs)
        self.checkpoint = checkpoint
        self.checkpoint_revision = checkpoint_revision
        self.C = float(C)
        self.embed_batch_size = int(embed_batch_size)
        self.device_requested = device
        self.class_weight = class_weight
        self._embedder = DNABertEmbedder(checkpoint, revision=checkpoint_revision,
                                         device=device, batch_size=embed_batch_size)

    def fit(self, variants: VariantInput, labels: np.ndarray) -> "DNABertLogistic":
        X = self._embedder.embed(variants.sequence)
        self.dim_ = int(X.shape[1])
        self.scaler_ = StandardScaler().fit(X)
        self.estimator_ = LogisticRegression(
            C=self.C, max_iter=3000, class_weight=self.class_weight
        ).fit(self.scaler_.transform(X), np.asarray(labels, dtype=int))
        self.fitted_ = True
        return self

    def predict_proba(self, variants: VariantInput) -> np.ndarray:
        self._require_fitted()
        X = self.scaler_.transform(self._embedder.embed(variants.sequence))
        return self.estimator_.predict_proba(X)[:, 1].astype(np.float64)

    def parameters(self) -> dict:
        used = getattr(self._embedder, "device_", None)
        return {
            **super().parameters(),
            "checkpoint": self.checkpoint,
            "checkpoint_revision_pinned": self.checkpoint_revision,
            "checkpoint_revision_used": getattr(self._embedder, "resolved_revision_", None),
            "C": self.C, "class_weight": self.class_weight,
            "embedding_dim": getattr(self, "dim_", None),
            "embedding_device_requested": self.device_requested or "cpu",
            # None when every window came from cache and no model was ever loaded; the hit/miss
            # counts below say which case this is.
            "embedding_device_used": str(used) if used is not None else None,
            "embedding_device_fingerprint": device_fingerprint(used),
            "embedding_cache_hits": getattr(self._embedder, "n_cache_hits_", None),
            "embedding_vectors_sha256": getattr(self._embedder, "vectors_sha256_", None),
            "embedding_cache_misses": getattr(self._embedder, "n_cache_misses_", None),
            "embedding_cache_partition": self._embedder.device_kind(),
        }
