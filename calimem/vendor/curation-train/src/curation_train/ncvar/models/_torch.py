"""Shared PyTorch scaffolding: device policy, determinism, and the numerical backend.

Identical in substance to the sibling packages' copy, because these rules solve problems that
are not specific to any one task and a divergent copy would be a silent portability bug.

Three rules, identical in intent to the sibling packages, because they solve problems that
are not specific to any one task.

**CPU is the frozen default; GPU is an explicit opt-in.** Every curation claim here is "the
same frozen recipe, refit on different data", which is only meaningful if a refit on
identical data reproduces the number exactly. Kernel selection and reduction order vary with
card and driver, so a GPU number is reproducible on *that* machine and not necessarily on
another. `--device cuda` is supported and recorded, and marks the run device-specific.

**TF32 is pinned off, and on modern NVIDIA hardware this is the load-bearing part.** Every
accelerator from Ampere onward (A100 = sm_80, Ada, Hopper, Blackwell) carries TF32 tensor
cores, which evaluate float32 matmuls with a 10-bit mantissa instead of 23. torch enables
TF32 for cuDNN by default. Leaving it at the default would let two different GPUs compute
materially different numbers under the same "frozen" recipe, with nothing in the result to
say so. Every setting is restored on exit, so importing this package never leaves global
torch state changed for anything else.

**Weights are initialised on CPU, then moved.** A CPU generator cannot seed a CUDA tensor, so
initialising after `.to(device)` silently draws from a different stream. Doing it in this
order also makes both devices start from identical parameters, so any CPU/GPU difference can
only be kernel arithmetic.
"""
from __future__ import annotations

import os
import random
from contextlib import contextmanager

import numpy as np


def require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "the neural baselines require torch; install it with "
            "`pip install -r requirements.txt`"
        ) from exc
    return torch


def resolve_device(requested: str | None):
    """Resolve a device string, refusing to silently fall back to CPU.

    Accepts ``"cpu"``, ``"cuda"`` (device 0) and ``"cuda:N"``. The indexed form exists for
    multi-GPU hosts: one fit uses one GPU -- there is no data parallelism here -- so on a
    4-GPU box the right pattern is four independent curation loops, one per card.
    ``CUDA_VISIBLE_DEVICES=N`` achieves the same isolation and is more robust when separate
    processes share a host, because it hides the other cards from every library.
    """
    torch = require_torch()
    if requested in (None, "cpu"):
        return torch.device("cpu")
    if not str(requested).startswith("cuda"):
        raise ValueError(f"unsupported device {requested!r}; use 'cpu', 'cuda', or 'cuda:N'")
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"device={requested!r} was requested but torch reports no CUDA device. Install a "
            "CUDA build of torch, or run with the frozen default device='cpu'."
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


def device_fingerprint(device) -> dict | None:
    """Everything needed to know WHICH accelerator produced a number.

    A result that records only "cuda" is not auditable across hosts.
    """
    if device is None:
        return None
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
    """Seed everything and force deterministic, full-precision kernels for one fit."""
    torch = require_torch()
    seed_everything(seed)
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    # warn_only is a SEPARATE piece of global state from the enabled flag. Restoring the flag
    # while hardcoding warn_only=True would silently downgrade a caller who had strict
    # determinism (raise-on-nondeterministic-op) configured before importing this package.
    previous_warn_only = getattr(torch, "is_deterministic_algorithms_warn_only_enabled",
                                 lambda: False)()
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
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)
        torch.backends.cuda.matmul.allow_tf32 = previous["matmul_tf32"]
        torch.backends.cudnn.allow_tf32 = previous["cudnn_tf32"]
        torch.backends.cudnn.benchmark = previous["cudnn_benchmark"]
        torch.backends.cudnn.deterministic = previous["cudnn_deterministic"]
        torch.set_float32_matmul_precision(previous["matmul_precision"])


#: The backend state `deterministic_session` guarantees, recorded in the result of every model that
#: TRAINS under torch (models with a frozen-embedding + sklearn head report null) so a
#: reader can confirm it rather than trust it.
FROZEN_BACKEND_STATE = {
    "allow_tf32_matmul": False,
    "allow_tf32_cudnn": False,
    "cudnn_benchmark": False,
    "cudnn_deterministic": True,
    "float32_matmul_precision": "highest",
    "deterministic_algorithms": True,
}


def init_weights(module, seed: int) -> None:
    """Xavier-uniform init from a dedicated generator, independent of data order."""
    torch = require_torch()
    from torch import nn

    generator = torch.Generator().manual_seed(seed)
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            fan_in = layer.weight.shape[1] * (layer.weight.shape[2] if layer.weight.dim() > 2 else 1)
            fan_out = layer.weight.shape[0] * (layer.weight.shape[2] if layer.weight.dim() > 2 else 1)
            bound = float(np.sqrt(6.0 / (fan_in + fan_out)))
            with torch.no_grad():
                layer.weight.uniform_(-bound, bound, generator=generator)
                if layer.bias is not None:
                    layer.bias.zero_()


def minibatches(n: int, batch_size: int, generator, shuffle: bool = True):
    torch = require_torch()
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]
