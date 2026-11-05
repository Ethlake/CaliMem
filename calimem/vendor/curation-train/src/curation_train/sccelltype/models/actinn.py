"""Clean-room native PyTorch implementation of the published ACTINN MLP."""
from __future__ import annotations

import copy
import random

import numpy as np

from ._torch import resolve_device
from ._torch import FROZEN_BACKEND_STATE, device_fingerprint as _raw_fingerprint
from .base import BaseCellTypeModel, Matrix, as_csr



def _fingerprint(device):
    """Fingerprint a device, tolerating `parameters()` being called before `fit()`."""
    if device is None:
        return None
    try:
        return _raw_fingerprint(device)
    except Exception:                      # pragma: no cover - never break reporting
        return {"device": str(device)}

class ACTINNClassifier(BaseCellTypeModel):
    """100-50-25 ReLU network following Ma & Pellegrini (2020)."""

    name = "actinn"

    def __init__(
        self,
        *,
        hidden_dims: tuple[int, ...] = (100, 50, 25),
        learning_rate: float = 1e-4,
        weight_decay: float = 0.005,
        batch_size: int = 128,
        max_epochs: int = 50,
        patience: int = 8,
        device: str | None = None,
        **kwargs: object,
    ):
        super().__init__(**kwargs)
        self.hidden_dims = tuple(map(int, hidden_dims))
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.device_requested = device

    def _torch(self):
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise ImportError("ACTINN requires torch; install requirements.txt") from exc
        return torch, nn

    def _batches(self, X, y, *, shuffle: bool):
        order = np.arange(X.shape[0])
        if shuffle:
            self.rng_.shuffle(order)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            yield X[idx].toarray().astype(np.float32, copy=False), y[idx]

    def fit(
        self,
        X: Matrix,
        y: np.ndarray,
        *,
        X_val: Matrix | None = None,
        y_val: np.ndarray | None = None,
    ) -> "ACTINNClassifier":
        torch, nn = self._torch()
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.rng_ = np.random.default_rng(self.seed)
        # CPU is the reproducible default across machines. GPU execution is an
        # explicit opt-in because exact kernels can vary across CUDA stacks.
        # `resolve_device` is shared with the other torch models so that all three refuse
        # to fall back silently: `device="cuda"` on a machine without CUDA used to build a
        # `torch.device` happily and only fail deep inside `.to()`, which reads as a model
        # bug rather than a misconfigured run.
        self.device_ = resolve_device(self.device_requested)
        X = as_csr(X).astype(np.float32)
        y = np.asarray(y, dtype=str)
        self.classes_ = np.unique(y)
        label_to_index = {label: i for i, label in enumerate(self.classes_)}
        y_index = np.asarray([label_to_index[value] for value in y], dtype=np.int64)
        if X_val is None or y_val is None:
            # Early stopping is intentionally isolated inside the supplied
            # training data. Canonical benchmark val/test labels are scorer-only.
            holdout = np.zeros(len(y_index), dtype=bool)
            for class_index in range(len(self.classes_)):
                positions = np.flatnonzero(y_index == class_index)
                positions = self.rng_.permutation(positions)
                n_holdout = min(max(int(np.floor(len(positions) * 0.10)), 1), len(positions) - 1)
                if n_holdout > 0:
                    holdout[positions[:n_holdout]] = True
            if holdout.any():
                X_val, y_val = X[holdout], y_index[holdout]
                X, y_index = X[~holdout], y_index[~holdout]
            else:
                X_val = y_val = None
        else:
            X_val = as_csr(X_val).astype(np.float32)
            y_val = np.asarray([label_to_index.get(str(value), -1) for value in y_val], dtype=np.int64)
            keep = y_val >= 0
            X_val, y_val = X_val[keep], y_val[keep]
            if not keep.any():
                X_val = y_val = None
        self.internal_train_size_ = int(X.shape[0])
        self.internal_val_size_ = 0 if X_val is None else int(X_val.shape[0])

        layers: list[object] = []
        width = X.shape[1]
        for hidden in self.hidden_dims:
            layers.extend([nn.Linear(width, hidden), nn.ReLU()])
            width = hidden
        layers.append(nn.Linear(width, len(self.classes_)))
        # Build -> initialize -> move. Initializing AFTER `.to(device)` draws from the CUDA
        # RNG, so CPU and GPU start from DIFFERENT weights and the two runs are not the same
        # experiment: measured, that gave known macro F1 0.786 (cpu) vs 0.692 (cuda) on
        # pbmc_open_set -- a 0.094 gap, larger than actinn's own null-curation band. In this
        # order both devices start identical and any remaining difference can only come from
        # kernel arithmetic. `ssvae` already follows this rule; ACTINN predates
        # it. Weights come from a dedicated generator so the draw does not depend on how much
        # global RNG was consumed before it.
        self.network_ = nn.Sequential(*layers)
        generator = torch.Generator().manual_seed(self.seed + 1)
        for module in self.network_.modules():
            if isinstance(module, nn.Linear):
                bound = float(np.sqrt(6.0 / (module.in_features + module.out_features)))
                with torch.no_grad():
                    module.weight.uniform_(-bound, bound, generator=generator)
                    module.bias.zero_()
        self.network_.to(self.device_)
        optimizer = torch.optim.Adam(
            self.network_.parameters(),
            lr=self.learning_rate,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: 0.95 ** (step // 1_000),
        )
        criterion = nn.CrossEntropyLoss()

        def objective(logits, targets):
            """Return (total, cross_entropy).

            The optimizer steps on `total` (the published ACTINN objective, unchanged).
            Early stopping monitors `cross_entropy` ONLY. Monitoring the total is a trap:
            the L2 term depends on the weights but not the data, and it decays
            monotonically as training shrinks the weights, so it outruns the
            cross-entropy signal, the monitor falls every single epoch, `stale` never
            increments, and the "best" checkpoint is always the last one -- i.e. no early
            stopping at all, while the result JSON still advertises `patience`.
            """
            classification = criterion(logits, targets)
            # TensorFlow's l2_loss is half the squared L2 norm. Restrict the
            # penalty to weight matrices rather than silently regularizing bias.
            l2 = sum(
                0.5 * parameter.square().sum()
                for name, parameter in self.network_.named_parameters()
                if name.endswith("weight")
            )
            return classification + self.weight_decay * l2, classification

        best_state = copy.deepcopy(self.network_.state_dict())
        best_loss = float("inf")
        self.selected_epoch_ = 0
        stale = 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            self.network_.train()
            train_sum = 0.0
            train_ce_sum = 0.0
            train_n = 0
            for xb, yb in self._batches(X, y_index, shuffle=True):
                inputs = torch.from_numpy(xb).to(self.device_)
                targets = torch.from_numpy(yb).to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                loss, cross_entropy = objective(self.network_(inputs), targets)
                loss.backward()                       # step on the full published objective
                optimizer.step()
                scheduler.step()
                train_sum += float(loss.detach()) * len(yb)
                train_ce_sum += float(cross_entropy.detach()) * len(yb)
                train_n += len(yb)
            total = train_sum / max(train_n, 1)
            monitor = train_ce_sum / max(train_n, 1)   # ... but select on cross-entropy
            if X_val is not None and y_val is not None:
                self.network_.eval()
                val_sum = 0.0
                val_ce_sum = 0.0
                val_n = 0
                with torch.no_grad():
                    for xb, yb in self._batches(X_val, y_val, shuffle=False):
                        loss, cross_entropy = objective(
                            self.network_(torch.from_numpy(xb).to(self.device_)),
                            torch.from_numpy(yb).to(self.device_),
                        )
                        val_sum += float(loss) * len(yb)
                        val_ce_sum += float(cross_entropy) * len(yb)
                        val_n += len(yb)
                total = val_sum / max(val_n, 1)
                monitor = val_ce_sum / max(val_n, 1)
            self.history_.append(
                {"epoch": epoch + 1, "monitor_loss": monitor, "objective_loss": total}
            )
            if monitor < best_loss - 1e-6:
                best_loss = monitor
                best_state = copy.deepcopy(self.network_.state_dict())
                self.selected_epoch_ = epoch + 1
                stale = 0
            else:
                stale += 1
            if X_val is not None and epoch >= 4 and stale >= self.patience:
                break
        self.network_.load_state_dict(best_state)
        self.best_loss_ = best_loss
        return self

    def predict_proba(self, X: Matrix) -> np.ndarray:
        torch, _ = self._torch()
        X = as_csr(X).astype(np.float32)
        dummy = np.zeros(X.shape[0], dtype=np.int64)
        values = []
        self.network_.eval()
        with torch.no_grad():
            for xb, _ in self._batches(X, dummy, shuffle=False):
                logits = self.network_(torch.from_numpy(xb).to(self.device_))
                values.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(values)

    def parameters(self) -> dict[str, object]:
        return {
            **super().parameters(),
            "hidden_dims": list(self.hidden_dims),
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "regularization": (
                f"{self.weight_decay:g} * TensorFlow-style l2_loss(weights only)"
            ),
            "initialization": "Xavier uniform weights, zero bias",
            "learning_rate_schedule": "staircase 0.95 every 1000 optimizer steps",
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "device": str(getattr(self, "device_", self.device_requested or "cpu")),
            # Recorded so a cuda run is visibly device-specific rather than being pooled
            # with the frozen cross-machine CPU numbers. Same field on every torch model.
            "device_is_frozen_default": bool(
                str(getattr(self, "device_", self.device_requested or "cpu")) == "cpu"
            ),
            # WHICH accelerator, not just "cuda". A GPU result is reproducible on that card
            # and not necessarily on another, so the card, its compute capability and the
            # torch/CUDA build ride along with the number.
            "device_fingerprint": _fingerprint(getattr(self, "device_", None)),
            # The numerical backend this fit ran under. TF32 is pinned off: on any
            # Ampere-or-later card (A100 = sm_80) the torch default would compute float32
            # matmuls with a 10-bit mantissa instead of 23.
            "backend_state": dict(FROZEN_BACKEND_STATE),
            "early_stopping_split": "deterministic stratified 90/10 within training data",
            "early_stopping_monitor": "cross-entropy only (the L2 penalty is optimized, not monitored)",
            "selected_epoch": getattr(self, "selected_epoch_", None),
            "n_epochs_run": len(getattr(self, "history_", [])),
            "internal_train_size": getattr(self, "internal_train_size_", None),
            "internal_val_size": getattr(self, "internal_val_size_", None),
        }
