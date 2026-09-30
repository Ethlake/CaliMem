"""Shared PyTorch scaffolding for the neural integrators.

Three design rules that the rest of this package depends on, and that the neural models
must not quietly break.

**CPU is the frozen default; GPU is an explicit opt-in.** cuDNN/cuBLAS kernel selection,
reduction order and TF32 all vary across driver and card, so a GPU run is reproducible on
*that* machine and not necessarily on another. The benchmark's comparability rules are
built on byte-identical refits, so the shipped recipe pins ``device="cpu"``. Passing
``device="cuda"`` is supported and reported in the result, but it marks the run as
device-specific.

**Determinism is enforced, not hoped for.** Every model seeds python/numpy/torch, uses a
seeded generator for shuffling, and runs under ``use_deterministic_algorithms``. Weight
init is drawn from a dedicated generator so it does not depend on how many batches were
drawn before it.

**The reference is the only thing fitted.** These models see the curated training cells in
``fit`` and never see the query except through ``transform``. That is the same inductive
contract the classical correctors obey; see ``models/base.py``.
"""

from __future__ import annotations

import os
import random
from contextlib import contextmanager

import numpy as np
from scipy import sparse


def require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "the neural integrators require torch; install it with "
            "`pip install -r requirements.txt`"
        ) from exc
    return torch


def resolve_device(requested: str | None):
    """Resolve a device string, refusing to silently fall back to CPU.

    A silent fallback would make a run labelled `cuda` produce CPU numbers, which is
    exactly the sort of invisible backend swap this package removed from Harmony.

    Accepts ``"cpu"``, ``"cuda"`` (which is device 0) and ``"cuda:N"``. The indexed form
    exists for multi-GPU hosts: on a 4-GPU box you can run four independent curation loops
    at once, one per card. ``CUDA_VISIBLE_DEVICES=N`` achieves the same isolation and is the
    more robust choice when several *processes* share a host, because it also hides the
    other cards from any library that might allocate on them; ``cuda:N`` is the convenient
    choice inside a single process. Either way there is **no data parallelism here** -- one
    fit uses one GPU, and these models are small enough that this is the right trade.
    """
    torch = require_torch()
    if requested in (None, "cpu"):
        return torch.device("cpu")
    if not str(requested).startswith("cuda"):
        raise ValueError(f"unsupported device {requested!r}; use 'cpu', 'cuda', or 'cuda:N'")
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"device={requested!r} was requested but torch reports no CUDA device. Install "
            "a CUDA build of torch, or run with the frozen default device='cpu'."
        )
    device = torch.device(requested)
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"device={requested!r} was requested but this host has "
            f"{torch.cuda.device_count()} CUDA device(s) visible "
            f"(cuda:0..cuda:{torch.cuda.device_count() - 1}). Note that CUDA_VISIBLE_DEVICES "
            "renumbers devices: 'cuda:0' under CUDA_VISIBLE_DEVICES=2 is physical GPU 2."
        )
    return device


def device_fingerprint(device) -> dict:
    """Everything needed to know WHICH accelerator produced a number.

    A `--device cuda` result is reproducible on that card and not necessarily on another, so
    a record that says only "cuda" is not auditable. This captures the card, its compute
    capability, the CUDA/torch build, and whether the cuBLAS workspace was pinned -- the
    things that actually move float arithmetic between hosts.
    """
    torch = require_torch()
    fingerprint = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if getattr(device, "type", None) == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(index)
        fingerprint.update({
            "device_index": int(index),
            "device_name": torch.cuda.get_device_name(index),
            "device_capability": f"sm_{major}{minor}",
            "cuda_version": torch.version.cuda,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "device_count": int(torch.cuda.device_count()),
        })
    return fingerprint


def seed_everything(seed: int) -> None:
    torch = require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def deterministic_session(seed: int):
    """Seed everything and force deterministic, FULL-PRECISION kernels for one fit.

    **TF32 is pinned off, and on modern NVIDIA hardware that is the load-bearing part of
    this function.** Every accelerator from Ampere onward (A100 = sm_80, Ada, Hopper,
    Blackwell) carries TF32 tensor cores, which evaluate float32 matmuls with a **10-bit
    mantissa instead of 23**. torch enables TF32 for cuDNN by default, and the matmul
    default has moved across torch releases. That is a far larger perturbation than the
    reduction-order differences this package already measures between CPU and GPU, and it is
    *hardware-dependent* -- so leaving it at the default would let an A100 and a consumer
    card compute materially different numbers under the same frozen recipe, with nothing in
    the result to say so.

    Pinning it costs speed on Ampere-class cards. That is the correct trade for a benchmark
    whose entire premise is that the model is frozen and only the data varies: a curation
    delta must not be contaminated by which GPU happened to run it.

    `cudnn.benchmark` is disabled for the same reason -- it autotunes kernel choice per
    input shape, so the selected algorithm, and therefore the arithmetic, can depend on what
    ran before it in the same process. Every setting is restored on exit, so importing this
    package never leaves global torch state changed for anything else.
    """
    torch = require_torch()
    seed_everything(seed)
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous = {
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=True)
        torch.backends.cuda.matmul.allow_tf32 = previous["matmul_tf32"]
        torch.backends.cudnn.allow_tf32 = previous["cudnn_tf32"]
        torch.backends.cudnn.benchmark = previous["cudnn_benchmark"]
        torch.backends.cudnn.deterministic = previous["cudnn_deterministic"]
        torch.set_float32_matmul_precision(previous["matmul_precision"])


#: The backend state `deterministic_session` guarantees, recorded in every neural result so
#: a reader can confirm it rather than trust it.
FROZEN_BACKEND_STATE = {
    "allow_tf32_matmul": False,
    "allow_tf32_cudnn": False,
    "cudnn_benchmark": False,
    "cudnn_deterministic": True,
    "float32_matmul_precision": "highest",
    "deterministic_algorithms": True,
}


def to_dense_float32(X) -> np.ndarray:
    if sparse.issparse(X):
        return X.toarray().astype(np.float32, copy=False)
    return np.asarray(X, dtype=np.float32)


class Standardizer:
    """Feature standardization fitted on the REFERENCE and reused for the query.

    Reusing the reference's mean and scale is what keeps the mapping inductive: a query
    cell is measured on the reference's scale rather than renormalising itself. Fitting
    this on the query would leak query statistics into its own embedding.
    """

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0)
        self.scale_ = np.maximum(X.std(axis=0), 1e-6)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.scale_).astype(np.float32, copy=False)


def batch_codes(batches, categories: list[str]) -> np.ndarray:
    """Integer codes over a FIXED reference category order; -1 for unseen batches."""
    lookup = {value: index for index, value in enumerate(categories)}
    return np.asarray([lookup.get(str(value), -1) for value in np.asarray(batches)], dtype=np.int64)


def one_hot(codes: np.ndarray, n_categories: int):
    """One-hot with an all-zero row for unseen batches (code -1)."""
    torch = require_torch()
    result = torch.zeros((len(codes), n_categories), dtype=torch.float32)
    known = codes >= 0
    if known.any():
        rows = torch.from_numpy(np.flatnonzero(known))
        columns = torch.from_numpy(codes[known])
        result[rows, columns] = 1.0
    return result


def minibatches(n: int, batch_size: int, generator, shuffle: bool = True):
    torch = require_torch()
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


def mlp(sizes: list[int], *, activation=None, final_activation: bool = False):
    """Plain MLP with LayerNorm; no dropout so that eval() and train() agree exactly."""
    torch = require_torch()
    from torch import nn

    activation = activation or nn.SiLU
    layers: list = []
    for index in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[index], sizes[index + 1]))
        if index < len(sizes) - 2 or final_activation:
            layers.append(nn.LayerNorm(sizes[index + 1]))
            layers.append(activation())
    return nn.Sequential(*layers)


def init_weights(module, seed: int) -> None:
    """Xavier-uniform init from a dedicated generator, so it is independent of data order."""
    torch = require_torch()
    from torch import nn

    generator = torch.Generator().manual_seed(seed)
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            bound = float(np.sqrt(6.0 / (layer.in_features + layer.out_features)))
            with torch.no_grad():
                layer.weight.uniform_(-bound, bound, generator=generator)
                layer.bias.zero_()
