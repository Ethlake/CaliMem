"""A 1D CNN over the mutated sequence, trained from scratch.

Why this is in the roster. It is the third distinct method family -- no pretrained protein
language model, no position-indexed linear features -- and it is the baseline FLIP uses for
exactly this kind of protein fitness regression (Dallago, Mou, Johnston, Wittmann et al.,
"FLIP: Benchmarking transfer learning for protein engineering", *NeurIPS 2021 Datasets &
Benchmarks*; bioRxiv 2021.11.09.467890). FLIP is one of the benchmarks the task scorecard
names for protein variant-effect prediction, so this is a field baseline rather than an
architecture invented here.

What it can and cannot do. Convolutions are position-*equivariant*: a kernel that has learned
"a proline here breaks a helix" applies at every position, including positions the model never
saw labelled. That is precisely the property a position x amino-acid one-hot lacks, and it is
why a CNN can score above zero under a position-disjoint split where such a model cannot.
What it lacks is any knowledge of protein sequence beyond this one assay -- it starts from
random weights and sees a few thousand variants of a single protein, against the roughly 65M
unique natural sequences ESM-2 was pretrained on. Expect it between the two.
"""
from __future__ import annotations

import numpy as np

from ._features import AA_INDEX
from ._torch import (FROZEN_BACKEND_STATE, deterministic_session, device_fingerprint,
                     init_weights, minibatches, require_torch, resolve_device)
from .base import VariantEffectModel, VariantInput


def _sequence_tensor(sequences: np.ndarray) -> np.ndarray:
    """(N, 20, L) one-hot over amino acids; unknown residues become an all-zero column."""
    n = len(sequences)
    length = len(sequences[0])
    out = np.zeros((n, 20, length), dtype=np.float32)
    for row, seq in enumerate(sequences):
        for col, residue in enumerate(seq[:length]):
            index = AA_INDEX.get(residue)
            if index is not None:
                out[row, index, col] = 1.0
    return out


class SequenceCNN(VariantEffectModel):
    """Convolutional regressor over the full mutated sequence."""

    name = "seq_cnn"
    mechanism = "1D CNN over the one-hot mutated sequence (FLIP baseline family)"

    def __init__(self, *, channels: int = 128, kernel_size: int = 5, n_blocks: int = 2,
                 epochs: int = 60, batch_size: int = 64, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4, device: str | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.n_blocks = int(n_blocks)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.device_requested = device

    def _build(self):
        from torch import nn

        blocks: list = []
        in_channels = 20
        for _ in range(self.n_blocks):
            blocks += [
                nn.Conv1d(in_channels, self.channels, self.kernel_size,
                          padding=self.kernel_size // 2),
                nn.GroupNorm(1, self.channels),   # LayerNorm over (C, L); batch-size independent
                nn.SiLU(),
            ]
            in_channels = self.channels
        blocks += [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(self.channels, 1)]
        return nn.Sequential(*blocks)

    def fit(self, variants: VariantInput, scores: np.ndarray) -> "SequenceCNN":
        torch = require_torch()
        X = _sequence_tensor(variants.mutated_sequence)
        self.length_ = int(X.shape[2])
        y = np.asarray(scores, dtype=np.float32)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std()) or 1.0
        yz = (y - self.y_mean_) / self.y_std_

        self.device_ = resolve_device(self.device_requested)
        with deterministic_session(self.seed):
            self.module_ = self._build()
            init_weights(self.module_, self.seed + 1)
            self.module_.to(self.device_)
            optimizer = torch.optim.AdamW(self.module_.parameters(), lr=self.learning_rate,
                                          weight_decay=self.weight_decay)
            generator = torch.Generator().manual_seed(self.seed + 2)
            tx, ty = torch.from_numpy(X), torch.from_numpy(yz).unsqueeze(1)
            self.history_ = []
            self.module_.train()
            for _ in range(self.epochs):
                total, seen = 0.0, 0
                for index in minibatches(len(X), self.batch_size, generator):
                    xb, yb = tx[index].to(self.device_), ty[index].to(self.device_)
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
        X = _sequence_tensor(variants.mutated_sequence)
        out = []
        self.module_.eval()
        with torch.no_grad():
            for start in range(0, len(X), 512):
                xb = torch.from_numpy(X[start : start + 512]).to(self.device_)
                out.append(self.module_(xb).squeeze(1).cpu().numpy())
        return (np.concatenate(out) * self.y_std_ + self.y_mean_).astype(np.float64)

    def parameters(self) -> dict:
        device = getattr(self, "device_", None)
        return {
            **super().parameters(),
            "channels": self.channels, "kernel_size": self.kernel_size,
            "n_blocks": self.n_blocks, "epochs": self.epochs, "batch_size": self.batch_size,
            "learning_rate": self.learning_rate, "weight_decay": self.weight_decay,
            "sequence_length": getattr(self, "length_", None),
            "device": str(device) if device is not None else (self.device_requested or "cpu"),
            "device_is_frozen_default": str(device or "cpu") == "cpu",
            "device_fingerprint": device_fingerprint(device),
            "backend_state": dict(FROZEN_BACKEND_STATE),
            "final_train_loss": self.history_[-1] if getattr(self, "history_", None) else None,
        }
