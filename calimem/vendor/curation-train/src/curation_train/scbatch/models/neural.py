"""Two native neural integrators, spanning the two ways a network can remove a batch effect.

The distinction matters more here than in an ordinary benchmark, because this package scores
*curation*, and the two mechanisms differ in how much of the correction is learned from the
reference cells versus baked into the architecture:

``cvae``    **conditional generative.** Batch is fed to the decoder, so the encoder is
            pressured to produce a batch-free latent. The correction is largely
            *architectural* -- it happens whether or not the reference is well composed.
``mmd``     **distribution matching.** A maximum-mean-discrepancy penalty pulls the per-batch
            latent distributions together directly, in the spirit of SAUCIE. The correction
            is *learned*, so what it achieves is a property of the reference's composition --
            which makes `mmd` the more curation-sensitive of the two.

Both are members of the scIB benchmark roster (Luecken et al., *Nat Methods* 19:41-50, 2022),
which is the adoption criterion the frozen roster is selected on; see `models/__init__.py`.

Sources. Kingma & Welling, "Auto-Encoding Variational Bayes", ICLR 2014 (arXiv:1312.6114) --
the VAE. Lopez et al., "Deep generative modeling for single-cell transcriptomics", *Nat
Methods* 15, 1053-1058 (2018), doi:10.1038/s41592-018-0229-2 -- scVI, the conditional-VAE
formulation for single-cell batch correction. Amodio et al., "Exploring single-cell data with
deep multitasking neural networks", *Nat Methods* 16, 1139-1145 (2019),
doi:10.1038/s41592-019-0576-7 -- SAUCIE, MMD-regularised autoencoder integration.

**Deviation from scVI, stated plainly.** scVI's defining likelihood is negative-binomial or
zero-inflated NB over raw counts. Every dataset in this package sets
``allow_count_models: false`` -- their `counts` layers are not uniformly integer (lung is
91.8% non-integer among nonzero entries) -- so a count likelihood is unavailable and would be
fabricating a distribution the data does not have. ``cvae`` therefore uses a Gaussian
likelihood on standardized ``log1p`` expression. It is a conditional VAE in the scVI
*formulation*, not a reimplementation of scVI.
"""

from __future__ import annotations

import numpy as np

from ._torch import (
    FROZEN_BACKEND_STATE,
    Standardizer,
    batch_codes,
    deterministic_session,
    device_fingerprint,
    init_weights,
    minibatches,
    mlp,
    one_hot,
    require_torch,
    resolve_device,
    to_dense_float32,
)
from .base import IntegrationInput, IntegrationModel, IntegrationResult


class _NeuralIntegrator(IntegrationModel):
    """Shared fit/transform scaffolding: standardize on the reference, encode the query."""

    #: subclasses set this; it appears in the result metadata
    mechanism = ""

    def __init__(
        self,
        *,
        n_components: int = 50,
        seed: int = 0,
        latent_dim: int = 20,
        hidden: int = 256,
        n_layers: int = 2,
        epochs: int = 60,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        device: str | None = "cpu",
    ) -> None:
        super().__init__(n_components=n_components, seed=seed)
        self.latent_dim = int(latent_dim)
        self.hidden = int(hidden)
        self.n_layers = int(n_layers)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.device_requested = device

    # ------------------------------------------------------------------ subclass API --
    def _build(self, n_genes: int, n_batches: int) -> None:
        raise NotImplementedError

    def _loss(self, x, batch_onehot, epoch: int):
        raise NotImplementedError

    def _encode(self, x, batch_onehot):
        raise NotImplementedError

    def _parameters(self):
        return list(self.module_.parameters())

    # ------------------------------------------------------------------------- fit --
    def fit(self, reference: IntegrationInput) -> "_NeuralIntegrator":
        torch = require_torch()
        self.device_ = resolve_device(self.device_requested)
        X = to_dense_float32(reference.X)
        batches = np.asarray(reference.batch).astype(str)
        self.batch_categories_ = sorted(np.unique(batches).tolist())
        self.scaler_ = Standardizer().fit(X)
        Z = self.scaler_.transform(X)
        codes = batch_codes(batches, self.batch_categories_)

        with deterministic_session(self.seed):
            self._build(Z.shape[1], len(self.batch_categories_))
            # Initialize on CPU, THEN move. A CPU generator cannot seed CUDA tensors, and
            # doing it in this order also makes the starting weights identical on both
            # devices -- so a CPU/GPU difference can only come from kernel arithmetic,
            # never from a different initialization.
            init_weights(self.module_, self.seed + 1)
            self.module_.to(self.device_)
            optimizer = torch.optim.AdamW(
                self._parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )
            generator = torch.Generator().manual_seed(self.seed + 2)
            tensor_x = torch.from_numpy(Z)
            tensor_b = one_hot(codes, len(self.batch_categories_))
            self.history_ = []
            self.module_.train()
            for epoch in range(self.epochs):
                total, seen = 0.0, 0
                for index in minibatches(len(Z), self.batch_size, generator):
                    xb = tensor_x[index].to(self.device_)
                    bb = tensor_b[index].to(self.device_)
                    optimizer.zero_grad(set_to_none=True)
                    loss = self._loss(xb, bb, epoch)
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * len(index)
                    seen += len(index)
                self.history_.append(total / max(seen, 1))
            self.module_.eval()
        self.fitted_ = True
        return self

    # -------------------------------------------------------------------- transform --
    def transform(self, query: IntegrationInput) -> IntegrationResult:
        torch = require_torch()
        self._require_fitted()
        X = to_dense_float32(query.X)
        batches = np.asarray(query.batch).astype(str)
        codes = batch_codes(batches, self.batch_categories_)
        unmatched = int((codes < 0).sum())
        Z = self.scaler_.transform(X)
        tensor_x = torch.from_numpy(Z)
        tensor_b = one_hot(codes, len(self.batch_categories_))
        chunks = []
        self.module_.eval()
        with torch.no_grad():
            for start in range(0, len(Z), 4096):
                xb = tensor_x[start : start + 4096].to(self.device_)
                bb = tensor_b[start : start + 4096].to(self.device_)
                chunks.append(self._encode(xb, bb).cpu().numpy())
        embedding = np.vstack(chunks).astype(np.float32)
        return IntegrationResult(
            embedding,
            {
                **self._base_metadata(),
                "backend": f"native torch ({self.mechanism})",
                "mechanism": self.mechanism,
                "device": str(self.device_),
                "device_is_frozen_default": bool(str(self.device_) == "cpu"),
                # WHICH accelerator, not just "cuda". A GPU result is reproducible on that
                # card and not necessarily on another, so the card, its compute capability
                # and the torch/CUDA build ride along with the number.
                "device_fingerprint": device_fingerprint(self.device_),
                # The numerical backend this fit ran under. TF32 is pinned off; on any
                # Ampere-or-later card (A100 = sm_80) leaving it at the torch default would
                # compute float32 matmuls with a 10-bit mantissa instead of 23.
                "backend_state": dict(FROZEN_BACKEND_STATE),
                "latent_dim": self.latent_dim,
                "embedding_width": self.latent_dim,
                "hidden": self.hidden,
                "n_layers": self.n_layers,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "final_train_loss": self.history_[-1] if self.history_ else None,
                "reference_batches": self.batch_categories_,
                "query_cells_without_reference_batch": unmatched,
            },
            query.obs_names.copy(),
        ).validate(query.X.shape[0], query.obs_names)


# ====================================================================== conditional VAE ==
class ConditionalVAE(_NeuralIntegrator):
    """Conditional VAE: batch is a decoder covariate, so the latent is pressured batch-free."""

    key = "cvae"
    mechanism = "conditional generative (scVI formulation, Gaussian likelihood)"

    def __init__(self, *, kl_weight: float = 1.0, warmup_epochs: int = 20, **kwargs) -> None:
        super().__init__(**kwargs)
        self.kl_weight = float(kl_weight)
        self.warmup_epochs = int(warmup_epochs)

    def _build(self, n_genes: int, n_batches: int) -> None:
        torch = require_torch()
        from torch import nn

        widths = [n_genes] + [self.hidden] * self.n_layers
        self.module_ = nn.ModuleDict(
            {
                "encoder": mlp(widths, final_activation=True),
                "mu": nn.Linear(self.hidden, self.latent_dim),
                "logvar": nn.Linear(self.hidden, self.latent_dim),
                # The decoder receives the batch one-hot: the latent does not have to carry
                # batch identity to reconstruct, so it is free not to.
                "decoder": mlp(
                    [self.latent_dim + n_batches] + [self.hidden] * self.n_layers + [n_genes]
                ),
            }
        )
        self._generator = torch.Generator(device="cpu").manual_seed(self.seed + 3)

    def _posterior(self, x):
        h = self.module_["encoder"](x)
        return self.module_["mu"](h), self.module_["logvar"](h).clamp(-8.0, 8.0)

    def _loss(self, x, batch_onehot, epoch: int):
        torch = require_torch()
        mu, logvar = self._posterior(x)
        noise = torch.randn(mu.shape, generator=self._generator).to(mu.device)
        z = mu + noise * torch.exp(0.5 * logvar)
        reconstruction = self.module_["decoder"](torch.cat([z, batch_onehot], dim=1))
        mse = torch.nn.functional.mse_loss(reconstruction, x, reduction="none").sum(dim=1).mean()
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(dim=1).mean()
        # Linear KL warm-up: without it the posterior collapses before the decoder can use z.
        ramp = min(1.0, (epoch + 1) / max(self.warmup_epochs, 1))
        return mse + self.kl_weight * ramp * kl

    def _encode(self, x, batch_onehot):
        return self._posterior(x)[0]                     # posterior mean, not a sample


# ============================================================== MMD autoencoder (SAUCIE) ==
class MMDAutoencoder(_NeuralIntegrator):
    """Autoencoder whose latent per-batch distributions are pulled together by an MMD penalty.

    The objective is explicit and inspectable: reconstruct, and make the latent distribution
    of every batch match a reference batch under a multi-bandwidth Gaussian kernel. The
    correction is learned rather than architectural, and the target is a
    distribution rather than an adversary, so it degrades more gracefully when a batch is
    small.
    """

    key = "mmd"
    mechanism = "distribution matching (MMD penalty, SAUCIE formulation)"

    #: Multi-bandwidth Gaussian kernel; a single bandwidth is brittle to latent scale.
    BANDWIDTHS = (1.0, 2.0, 4.0, 8.0, 16.0)

    def __init__(self, *, mmd_weight: float = 20.0, warmup_epochs: int = 15, **kwargs) -> None:
        super().__init__(**kwargs)
        self.mmd_weight = float(mmd_weight)
        self.warmup_epochs = int(warmup_epochs)

    def _build(self, n_genes: int, n_batches: int) -> None:
        from torch import nn

        widths = [n_genes] + [self.hidden] * self.n_layers + [self.latent_dim]
        self.module_ = nn.ModuleDict(
            {
                "encoder": mlp(widths),
                "decoder": mlp([self.latent_dim] + [self.hidden] * self.n_layers + [n_genes]),
            }
        )
        self.n_batches_ = int(n_batches)

    @classmethod
    def _mmd(cls, a, b):
        torch = require_torch()

        def kernel(u, v):
            distance = torch.cdist(u, v).pow(2)
            return sum(torch.exp(-distance / (2.0 * w**2)) for w in cls.BANDWIDTHS)

        return kernel(a, a).mean() + kernel(b, b).mean() - 2.0 * kernel(a, b).mean()

    def _loss(self, x, batch_onehot, epoch: int):
        torch = require_torch()
        z = self.module_["encoder"](x)
        reconstruction = self.module_["decoder"](z)
        mse = torch.nn.functional.mse_loss(reconstruction, x, reduction="none").sum(dim=1).mean()
        codes = batch_onehot.argmax(dim=1)
        present = [int(c) for c in torch.unique(codes).tolist() if bool((codes == c).sum() >= 2)]
        penalty = torch.zeros((), device=z.device)
        if len(present) > 1:
            anchor = z[codes == present[0]]
            for code in present[1:]:
                penalty = penalty + self._mmd(anchor, z[codes == code])
            penalty = penalty / (len(present) - 1)
        ramp = min(1.0, (epoch + 1) / max(self.warmup_epochs, 1)) * self.mmd_weight
        return mse + ramp * penalty

    def _encode(self, x, batch_onehot):
        return self.module_["encoder"](x)
