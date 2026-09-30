"""`ssvae` -- the semi-supervised deep generative annotator.

`actinn` is a discriminative feed-forward MLP: every class is a row of a final weight
matrix, learned by gradient descent, and nothing about the training set survives into
inference except those weights. `ssvae` decides a label a different way, which is the
point -- a benchmark that scores *curation* needs models that respond to the training data
through different channels, not two tunings of the same one.

``ssvae``     **semi-supervised deep generative model.** A latent variable model whose prior
              over the latent space is a CLASS-INDEXED MIXTURE: the label is a generative
              cause of the expression profile, not just a target. The classifier is a
              posterior q(c|z) trained jointly with a reconstruction objective, so the model
              is penalised for training cells it cannot generate as well as for cells it
              mislabels -- it notices a corrupted or mixed reference through the likelihood,
              which a purely discriminative loss cannot see.

This is the scANVI formulation, and that is why it is in the frozen roster: scANVI is a
member of the scIB benchmark roster (Luecken et al., *Nat Methods* 19:41-50, 2022) and of the
Open Problems label-projection task, so it is a deep annotator the field actually benchmarks.
A prototypical-network annotator (`protonet`) was implemented and measured alongside it and
was a slightly better instrument, but no prototypical-network method is a standard member of
the cell-type annotation benchmarks, so it was cut when the roster was capped at five. See
`models/__init__.py`.

Sources, all verified against Crossref/arXiv.

* Xu C., Lopez R., Mehlman E., Regier J., Jordan M. I. & Yosef N., "Probabilistic
  harmonization and annotation of single-cell transcriptomics data with deep generative
  models", *Molecular Systems Biology* 17, e9620 (2021), doi:10.15252/msb.20209620 -- scANVI.
* Kingma D. P., Mohamed S., Rezende D. J. & Welling M., "Semi-supervised Learning with Deep
  Generative Models", *NIPS 2014*, pp. 3581-3589 -- the M2 model, the
  labelled-ELBO-plus-weighted-classification objective scANVI inherits. No DOI; the
  preprint is arXiv:1406.5298, which lists the middle two authors in the other order
  (Rezende before Mohamed). The proceedings order is used above.
* Lopez R., Regier J., Cole M. B., Jordan M. I. & Yosef N., "Deep generative modeling for
  single-cell transcriptomics", *Nature Methods* 15, 1053-1058 (2018),
  doi:10.1038/s41592-018-0229-2 -- scVI, whose encoder/decoder scANVI builds on.

A clean-room implementation from the papers. It does not import, copy or depend on
``scvi-tools``; deviations are stated in the class docstring rather than left to be
discovered.
"""
from __future__ import annotations

import copy

import numpy as np

from ._torch import (
    FROZEN_BACKEND_STATE,
    device_fingerprint as _raw_fingerprint,
    deterministic_session,
    init_weights,
    minibatches,
    mlp,
    require_torch,
    resolve_device,
    stratified_holdout,
    to_dense_float32,
)
from .base import BaseCellTypeModel, Matrix, as_csr



def _fingerprint(device):
    """Fingerprint a device, tolerating `parameters()` being called before `fit()`."""
    if device is None:
        return None
    try:
        return _raw_fingerprint(device)
    except Exception:                      # pragma: no cover - never break reporting
        return {"device": str(device)}

class _NeuralClassifier(BaseCellTypeModel):
    """Shared fit/predict scaffolding for the torch annotators.

    Handles the parts that must be identical across models so that a difference between two
    of them is a difference of method: device policy, the deterministic session, the epoch
    loop, the optional early-stopping holdout taken *inside* the supplied training rows,
    best-checkpoint selection, and chunked inference.

    **No feature scaling.** Both models consume the runner's frozen ``log1p(CP10k)`` HVG
    matrix directly, as `actinn`, `centroid` and `knn` already do. A per-gene z-score fitted
    on the training rows was tried first -- it is the obvious inductive transform, and the
    sibling batch-integration package uses one -- and it costs a lot of score here, because
    every evaluation split in this benchmark is a *different technology or protocol* by
    construction: dividing by the reference's per-gene standard deviation bakes the
    reference protocol's noise scale into the representation and inflates near-constant
    genes. Measured on ``--split val``, seed 0, through the full runner with the shipped
    recipe otherwise unchanged, on all six model x dataset pairs. (`protonet` was retired from
    the roster after this measurement; its three rows are kept because they are part of the
    evidence for this decision and deleting them would leave the conclusion unsupported.)::

        protonet  pancreas_crosstech  0.7730 z-scored -> 0.8682 raw   (+0.0952)
        protonet  pbmc_open_set       0.7140 z-scored -> 0.7954 raw   (+0.0814, known macro F1)
        protonet  pbmc_crossprotocol  0.8203 z-scored -> 0.8344 raw   (+0.0141)
        ssvae     pancreas_crosstech  0.7872 z-scored -> 0.8509 raw   (+0.0637)
        ssvae     pbmc_open_set       0.7637 z-scored -> 0.8088 raw   (+0.0451, known macro F1)
        ssvae     pbmc_crossprotocol  0.8167 z-scored -> 0.8136 raw   (-0.0031)

    Raw wins five of six. The sixth goes the other way by 0.003, inside that model's own
    noise floor, and is recorded rather than dropped. The gap tracks how far the split
    reaches -- largest where whole sequencing technologies are held out, ~zero where the
    splits are protocols within one tissue -- which is what the explanation predicts.
    Neither source paper standardizes either, so raw is also the faithful reading.

    **No early stopping either (``early_stopping=False``).** Both models train a fixed
    budget and keep the final weights, which is what both source recipes do -- Snell et al.
    train a fixed episode count under a learning-rate schedule, and ``scvi-tools`` defaults
    scANVI to ``early_stopping=False`` -- but the reason it is not overridden here is
    measured. `actinn`'s convention, a stratified 10% holdout taken inside the training rows,
    does not work for these two: **every evaluation split in this benchmark is a different
    technology, protocol or study by construction, so an in-distribution holdout cannot see
    transfer degradation.** Traced per epoch on `pancreas_crosstech`, the holdout accuracy is
    0.961 after one epoch and never leaves 0.96-0.98, while cross-technology validation macro
    F1 is still moving over a 0.15-wide range; on `pbmc_open_set` the monitor selected epoch
    2 for `ssvae`, where validation known macro F1 is 0.658 against 0.81 at the plateau --
    and 0.4438 after the runner's 0.70 rejection, because a two-epoch model is not confident
    enough to clear it. Every monitor tried (cross-entropy, error rate,
    error-rate-with-cross-entropy tie-break) selected an epoch in the first three. So the
    checkpointing machinery stays, ``early_stopping=True`` turns it on, and the shipped
    recipe does not use it: on this package's splits every monitor selects a near-first
    epoch, so the fixed budget is both simpler and better. The machinery is retained
    because a future dataset with a genuine validation signal would need it.
    """

    #: one-line description of the decision mechanism; reported in `parameters()`
    mechanism = ""
    #: what the early-stopping monitor measures; reported in `parameters()`
    monitor_description = (
        "internal-holdout error rate, cross-entropy as a sub-granularity tie-break"
    )
    #: rows per forward pass at inference; bounds peak memory, never changes a result
    predict_chunk = 4096

    def __init__(
        self,
        *,
        hidden: int = 128,
        n_layers: int = 1,
        max_epochs: int = 40,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        early_stopping: bool = False,
        patience: int = 8,
        device: str | None = None,
        **kwargs: object,
    ):
        super().__init__(**kwargs)
        self.hidden = int(hidden)
        self.n_layers = int(n_layers)
        self.max_epochs = int(max_epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        # OFF by default, and that is a measurement, not laziness. See the class docstring.
        self.early_stopping = bool(early_stopping)
        self.patience = int(patience)
        self.device_requested = device

    # ------------------------------------------------------------------ subclass API --
    def _build(self, n_features: int, n_classes: int) -> None:
        raise NotImplementedError

    def _optimizer(self):
        torch = require_torch()
        return torch.optim.Adam(
            self.module_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

    def _prepare(self, train_labels: np.ndarray) -> None:
        """Hook for per-fit bookkeeping that needs the internal training labels."""

    def _train_epoch(self, x, targets, optimizer, generator, epoch: int) -> float:
        raise NotImplementedError

    def _monitor(self, x, targets, x_val, targets_val) -> float:
        raise NotImplementedError

    @staticmethod
    def _selection_score(errors: int, cross_entropy: float, n: int) -> float:
        """Pack (holdout error count, holdout cross-entropy) into one comparable float.

        **Error rate first, cross-entropy only as a tie-break.** Selecting on cross-entropy
        alone -- the obvious choice, and what `actinn` does -- picks a checkpoint one to
        three epochs into training on both models here, because a softmax over logits or
        distances becomes *confident* several times faster than it becomes *correct*: the
        holdout loss starts climbing from the overconfident tail while holdout accuracy is
        still improving. Measured on `pbmc_open_set`, seed 0, with a 100-epoch `ssvae`
        budget, the cross-entropy monitor selected epoch 2 (validation known macro F1 0.658,
        and 0.4438 after the runner's 0.70 rejection, because a 2-epoch model is not
        confident enough to clear it) where the plateau from epoch ~24 on is 0.81. Error
        rate is also the quantity the benchmark actually scores an argmax against.

        The tie-break is scaled to stay strictly inside one error's worth of the score
        (``0.5/n`` against a granularity of ``1/n``), so it orders epochs that classify the
        same number of holdout cells correctly and can never outvote a real difference.
        Clipping at 1.0 keeps a diverging loss from dominating the packing.
        """
        return (errors + 0.5 * min(float(cross_entropy), 1.0)) / max(n, 1)

    def _finalize(self, x, targets) -> None:
        """Hook for state derived from ALL training rows after the weights are frozen."""

    def _probabilities(self, x):
        raise NotImplementedError

    # ------------------------------------------------------------------------- fit --
    def fit(
        self,
        X: Matrix,
        y: np.ndarray,
        *,
        X_val: Matrix | None = None,
        y_val: np.ndarray | None = None,
    ) -> "_NeuralClassifier":
        torch = require_torch()
        self.device_ = resolve_device(self.device_requested)
        X = as_csr(X).astype(np.float32)
        y = np.asarray(y, dtype=str)
        self.classes_ = np.unique(y)
        lookup = {label: index for index, label in enumerate(self.classes_)}
        y_index = np.asarray([lookup[value] for value in y], dtype=np.int64)

        Z = to_dense_float32(X)

        # Early stopping is OFF by default; see the `early_stopping` constructor argument
        # for the measurement behind that. When it is on, the monitor is isolated inside the
        # supplied training data: canonical validation/test matrices and labels are
        # scorer-only and never reach `fit`. The X_val/y_val arguments exist because
        # `BaseCellTypeModel` declares them; the runner does not use them, but an explicit
        # monitor from a caller turns monitoring on regardless of the flag.
        if X_val is not None and y_val is not None:
            monitor_Z = to_dense_float32(as_csr(X_val).astype(np.float32))
            monitor_y = np.asarray(
                [lookup.get(str(value), -1) for value in np.asarray(y_val)], dtype=np.int64
            )
            keep = monitor_y >= 0
            monitor_Z, monitor_y = monitor_Z[keep], monitor_y[keep]
            train_rows = np.arange(len(y_index))
            if not len(monitor_y):
                monitor_Z = monitor_y = None
        elif self.early_stopping:
            holdout = stratified_holdout(
                y_index, len(self.classes_), np.random.default_rng(self.seed)
            )
            train_rows = np.flatnonzero(~holdout)
            monitor_Z = Z[holdout] if holdout.any() else None
            monitor_y = y_index[holdout] if holdout.any() else None
        else:
            # No monitor: every supplied row trains, and the final weights are the model.
            train_rows = np.arange(len(y_index))
            monitor_Z = monitor_y = None
        self.internal_train_size_ = int(len(train_rows))
        self.internal_val_size_ = 0 if monitor_y is None else int(len(monitor_y))

        with deterministic_session(self.seed):
            self._build(Z.shape[1], len(self.classes_))
            # Initialize on CPU, THEN move. A CPU generator cannot seed CUDA tensors, and
            # this order also makes the starting weights identical on both devices, so any
            # CPU/GPU difference can only come from kernel arithmetic.
            init_weights(self.module_, self.seed + 1)
            self.module_.to(self.device_)
            optimizer = self._optimizer()
            generator = torch.Generator().manual_seed(self.seed + 2)

            train_x = torch.from_numpy(np.ascontiguousarray(Z[train_rows]))
            train_y = torch.from_numpy(y_index[train_rows])
            self._prepare(y_index[train_rows])
            monitor_x = None if monitor_Z is None else torch.from_numpy(monitor_Z)
            monitor_targets = None if monitor_y is None else torch.from_numpy(monitor_y)

            # Only snapshot when something can select a checkpoint; on the fixed-budget path
            # the final weights are the model and the copy would be dead work.
            best_state = (
                copy.deepcopy(self.module_.state_dict()) if monitor_Z is not None else None
            )
            best_loss = float("inf")
            self.selected_epoch_ = 0
            self.history_ = []
            stale = 0
            for epoch in range(self.max_epochs):
                self.module_.train()
                train_loss = self._train_epoch(
                    train_x, train_y, optimizer, generator, epoch
                )
                self.module_.eval()
                if monitor_x is None:
                    # Fixed budget: record the training loss for provenance, keep the final
                    # weights, and never checkpoint on a quantity that cannot see transfer.
                    self.history_.append(
                        {"epoch": epoch + 1, "train_loss": train_loss, "monitor_loss": None}
                    )
                    self.selected_epoch_ = epoch + 1
                    continue
                with torch.no_grad():
                    monitor = self._monitor(train_x, train_y, monitor_x, monitor_targets)
                self.history_.append(
                    {"epoch": epoch + 1, "train_loss": train_loss, "monitor_loss": monitor}
                )
                # Only a FINITE monitor may claim the checkpoint. A NaN compares false
                # against everything, so without this guard a diverged epoch neither
                # improves nor increments `stale`, and `patience` silently stops working.
                if np.isfinite(monitor) and monitor < best_loss - 1e-6:
                    best_loss = monitor
                    best_state = copy.deepcopy(self.module_.state_dict())
                    self.selected_epoch_ = epoch + 1
                    stale = 0
                else:
                    stale += 1
                if epoch >= 4 and stale >= self.patience:
                    break
            if monitor_x is not None:
                self.module_.load_state_dict(best_state)
            self.best_loss_ = best_loss if monitor_x is not None else None
            self.module_.eval()
            with torch.no_grad():
                # Prototypes and any other data-derived state are rebuilt from ALL supplied
                # training rows -- including the early-stopping holdout when there is one,
                # since that was spent on choosing when to stop rather than on fitting, and a
                # class representation should use every cell the curation provided.
                self._finalize(torch.from_numpy(Z), torch.from_numpy(y_index))
        return self

    # --------------------------------------------------------------------- inference --
    def predict_proba(self, X: Matrix) -> np.ndarray:
        torch = require_torch()
        if self.classes_ is None:
            raise RuntimeError("model is not fitted")
        Z = to_dense_float32(as_csr(X).astype(np.float32))
        tensor = torch.from_numpy(Z)
        chunks = []
        self.module_.eval()
        with torch.no_grad():
            for start in range(0, len(Z), self.predict_chunk):
                batch = tensor[start : start + self.predict_chunk].to(self.device_)
                chunks.append(self._probabilities(batch).cpu().numpy())
        return np.vstack(chunks).astype(np.float64)

    def parameters(self) -> dict[str, object]:
        device = str(getattr(self, "device_", self.device_requested or "cpu"))
        return {
            **super().parameters(),
            "backend": "native torch",
            "mechanism": self.mechanism,
            "device": device,
            # CPU is the frozen, cross-machine-comparable recipe. A cuda run is valid but
            # device-specific and must be recorded as such rather than pooled with CPU runs.
            "device_is_frozen_default": bool(device == "cpu"),
            # WHICH accelerator, not just "cuda". A GPU result is reproducible on that card
            # and not necessarily on another, so the card, its compute capability and the
            # torch/CUDA build ride along with the number.
            "device_fingerprint": _fingerprint(getattr(self, "device_", None)),
            # The numerical backend this fit ran under. TF32 is pinned off: on any
            # Ampere-or-later card (A100 = sm_80) the torch default would compute float32
            # matmuls with a 10-bit mantissa instead of 23.
            "backend_state": dict(FROZEN_BACKEND_STATE),
            "hidden": self.hidden,
            "n_layers": self.n_layers,
            "max_epochs": self.max_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "early_stopping": self.early_stopping,
            "patience": self.patience if self.early_stopping else None,
            "initialization": "Xavier uniform weights, zero bias, seeded CPU generator",
            "input_representation": (
                "runner-supplied log1p(CP10k) on the frozen HVG panel, unstandardized"
            ),
            "early_stopping_split": (
                "deterministic stratified 90/10 within training data"
                if self.early_stopping
                else "none; every supplied training row is used for training"
            ),
            "early_stopping_monitor": (
                self.monitor_description
                if self.early_stopping
                else "none; fixed budget, final weights kept"
            ),
            "selected_epoch": getattr(self, "selected_epoch_", None),
            "n_epochs_run": len(getattr(self, "history_", [])),
            "internal_train_size": getattr(self, "internal_train_size_", None),
            "internal_val_size": getattr(self, "internal_val_size_", None),
        }


# ================================================== semi-supervised deep generative ==
class SemiSupervisedVAEClassifier(_NeuralClassifier):
    """scANVI-style semi-supervised VAE with a class-indexed latent prior.

    Mechanism (Xu et al., *Mol Syst Biol* 17:e9620, 2021, doi:10.15252/msb.20209620; the
    labelled objective is the M2 model of Kingma et al., NIPS 2014). The generative story
    is hierarchical: a cell type ``c`` and a nuisance variable ``u ~ N(0, I)`` produce a
    latent state ``z ~ N(mu(u, c), sigma(u, c))``, which produces the expression profile
    ``x``. Inference runs ``q(z|x)``, a classifier ``q(c|z)``, and ``q(u|z, c)``. Because the
    prior over ``z`` is a mixture indexed by the label, the cell types are separated *in the
    latent space itself* rather than only by a discriminative head.

    Objective on labelled cells::

        -log p(x|z) + w * [ log q(z|x) - log p(z|u,c) + KL(q(u|z,c) || N(0,I)) - log p(c) ]
        + alpha * CE(q(c|mu_z(x)), c)

    with ``w`` a linear KL warm-up and ``alpha`` the classification weight (scvi-tools calls
    it ``classification_ratio``; 50 is its default). The ``alpha`` term is what makes a
    generative model into a competitive classifier -- without it the latent mixture is free
    to organise around whatever dominates the reconstruction.

    Why it belongs in a curation benchmark. The loss contains a likelihood term, so the model
    is penalised for reference cells it cannot *generate*, not only for ones it mislabels. A
    curation that removes ambiguous or low-quality cells changes the reconstruction term as
    well as the classification term, which is a channel `actinn` does not have.
    The flip side, stated honestly: most of its capacity is spent on reconstruction, so it
    should not be expected to beat a well-tuned discriminative model on macro F1, and on the
    two closed-set datasets it does not -- sixth of eight on `pancreas_crosstech` and seventh
    on `pbmc_crossprotocol`. It wins `pbmc_open_set` (0.8088 known macro F1, first of eight),
    where its posterior clears the runner's 0.70 rejection on 94% of cells; see
    ``models/README.md`` for why part of that is overconfidence rather than separation. It is
    also by a wide margin the most expensive model in the catalog.

    Deviations from scANVI, stated explicitly.

    1. **Gaussian likelihood on ``log1p(CP10k)``, not ZINB on counts.** scANVI's
       defining likelihood is zero-inflated negative binomial over raw UMI counts with a
       library-size latent. This benchmark's frozen representation is ``log1p(CP10k)`` on a
       train-derived HVG panel and the runner hands models exactly that matrix -- a count
       likelihood would be fabricating a distribution the input does not have. So this is
       scANVI's *hierarchical latent structure and objective*, not a reimplementation of
       scANVI's noise model.
    2. **No batch covariate.** scANVI conditions encoder and decoder on a batch index to
       harmonize studies. This package's annotation contract is ``fit(X, y)``; no batch
       vector is passed, and inventing one from the training obs would be a covariate the
       query cannot supply. Harmonization is the sibling package's task.
    3. **The unlabelled branch is not shipped.** scANVI's unlabelled ELBO marginalizes ``c``
       under ``q(c|z)``. Here ``fit`` only ever sees labelled reference rows -- the query is
       invisible at fit time by construction -- so that branch could never execute; it is
       omitted rather than shipped as unreachable code. With fully labelled data scANVI's
       objective *is* the labelled term above.
    4. **No dropout.** scvi-tools defaults to ``dropout_rate=0.1``. Dropout makes ``train()``
       and ``eval()`` different functions and adds a second RNG stream to keep deterministic
       across devices; it is set to zero here, consistent with every other torch model in
       this package.
    5. **KL warm-up over 20 epochs**, not scvi-tools' 400-epoch default, which never
       completes inside this package's 60-epoch budget -- the class-indexed prior would then
       never reach full weight, which is the one part of the model that distinguishes it.
       Architecture sizes (``n_hidden=128``, ``n_layers=1``, ``n_latent=10``) and the
       optimizer (Adam, lr 1e-3, ``eps=0.01``, weight decay 1e-6) are the scvi-tools
       defaults, as is ``early_stopping=False``.
    """

    name = "ssvae"
    mechanism = "semi-supervised deep generative model; posterior q(c|z) over a class-indexed latent prior"
    monitor_description = (
        "classifier error rate on the internal holdout, not the ELBO "
        "(cross-entropy as tie-break)"
    )
    # q(c|z) is a genuine categorical posterior and the emitted label is its argmax.
    confidence_is_posterior = True

    def __init__(
        self,
        *,
        n_latent: int = 10,
        n_latent_u: int = 10,
        hidden: int = 128,
        n_layers: int = 1,
        max_epochs: int = 60,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-6,
        adam_eps: float = 0.01,
        classification_ratio: float = 50.0,
        kl_warmup_epochs: int = 20,
        patience: int = 10,
        **kwargs: object,
    ):
        super().__init__(
            hidden=hidden,
            n_layers=n_layers,
            max_epochs=max_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            patience=patience,
            **kwargs,
        )
        self.n_latent = int(n_latent)
        self.n_latent_u = int(n_latent_u)
        self.adam_eps = float(adam_eps)
        self.classification_ratio = float(classification_ratio)
        self.kl_warmup_epochs = int(kl_warmup_epochs)

    # ------------------------------------------------------------------------ build --
    def _build(self, n_features: int, n_classes: int) -> None:
        torch = require_torch()
        from torch import nn

        body = [self.hidden] * self.n_layers
        self.module_ = nn.ModuleDict(
            {
                # q(z | x)
                "z_encoder": mlp([n_features] + body, final_activation=True),
                "z_mean": nn.Linear(self.hidden, self.n_latent),
                "z_logvar": nn.Linear(self.hidden, self.n_latent),
                # q(c | z) -- the classifier, and the only head used at prediction time
                "classifier": mlp([self.n_latent] + body + [n_classes]),
                # q(u | z, c)
                "u_encoder": mlp([self.n_latent + n_classes] + body, final_activation=True),
                "u_mean": nn.Linear(self.hidden, self.n_latent_u),
                "u_logvar": nn.Linear(self.hidden, self.n_latent_u),
                # p(z | u, c) -- the class-indexed prior that separates types in latent space
                "z_prior": mlp([self.n_latent_u + n_classes] + body, final_activation=True),
                "z_prior_mean": nn.Linear(self.hidden, self.n_latent),
                "z_prior_logvar": nn.Linear(self.hidden, self.n_latent),
                # p(x | z)
                "decoder": mlp([self.n_latent] + body + [n_features]),
                # per-gene observation log-variance, scVI's per-gene dispersion in Gaussian
                # form. A ParameterDict so it lives inside `module_` and moves with `.to()`;
                # `init_weights` only touches nn.Linear, so it stays at its zero init.
                "scale": nn.ParameterDict(
                    {"x_logvar": nn.Parameter(torch.zeros(n_features))}
                ),
            }
        )
        self.n_classes_ = int(n_classes)
        # A dedicated CPU generator for the reparameterization noise: drawing it on CPU and
        # moving it means the noise stream is identical on cpu and cuda, so a device
        # difference cannot come from a different sequence of samples.
        self._generator = torch.Generator(device="cpu").manual_seed(self.seed + 3)

    def _optimizer(self):
        torch = require_torch()
        return torch.optim.Adam(
            self.module_.parameters(),
            lr=self.learning_rate,
            eps=self.adam_eps,
            weight_decay=self.weight_decay,
        )

    # -------------------------------------------------------------------- likelihood --
    LOG_TWO_PI = float(np.log(2.0 * np.pi))

    @classmethod
    def _gaussian_logprob(cls, value, mean, logvar):
        return (
            -0.5 * (cls.LOG_TWO_PI + logvar + (value - mean).pow(2) / logvar.exp())
        ).sum(dim=1)

    @staticmethod
    def _standard_normal_kl(mean, logvar):
        return 0.5 * (logvar.exp() + mean.pow(2) - 1.0 - logvar).sum(dim=1)

    def _sample(self, mean, logvar):
        torch = require_torch()
        noise = torch.randn(mean.shape, generator=self._generator).to(mean.device)
        return mean + noise * (0.5 * logvar).exp()

    def _posterior_z(self, x):
        hidden = self.module_["z_encoder"](x)
        return self.module_["z_mean"](hidden), self.module_["z_logvar"](hidden).clamp(-8.0, 8.0)

    def _elbo(self, x, onehot, targets, epoch: int):
        torch = require_torch()
        z_mean, z_logvar = self._posterior_z(x)
        z = self._sample(z_mean, z_logvar)

        hidden_u = self.module_["u_encoder"](torch.cat([z, onehot], dim=1))
        u_mean = self.module_["u_mean"](hidden_u)
        u_logvar = self.module_["u_logvar"](hidden_u).clamp(-8.0, 8.0)
        u = self._sample(u_mean, u_logvar)

        hidden_prior = self.module_["z_prior"](torch.cat([u, onehot], dim=1))
        prior_mean = self.module_["z_prior_mean"](hidden_prior)
        prior_logvar = self.module_["z_prior_logvar"](hidden_prior).clamp(-8.0, 8.0)

        x_logvar = self.module_["scale"]["x_logvar"].clamp(-8.0, 8.0).expand_as(x)
        reconstruction = -self._gaussian_logprob(x, self.module_["decoder"](z), x_logvar)
        latent = (
            self._gaussian_logprob(z, z_mean, z_logvar)          # log q(z|x)
            - self._gaussian_logprob(z, prior_mean, prior_logvar)  # log p(z|u,c)
            + self._standard_normal_kl(u_mean, u_logvar)         # KL(q(u|z,c) || p(u))
            + float(np.log(self.n_classes_))                     # -log p(c), uniform prior
        )
        # Linear KL warm-up. Without it the class-indexed prior collapses to the aggregate
        # posterior before the decoder can make any use of z.
        ramp = min(1.0, (epoch + 1) / max(self.kl_warmup_epochs, 1))
        elbo = (reconstruction + ramp * latent).mean()
        # The classification term uses the posterior MEAN, which is exactly what inference
        # uses, so the head is trained on the input it is later asked about.
        classification = torch.nn.functional.cross_entropy(
            self.module_["classifier"](z_mean), targets
        )
        return elbo + self.classification_ratio * classification

    # ------------------------------------------------------------------------ train --
    def _train_epoch(self, x, targets, optimizer, generator, epoch: int) -> float:
        torch = require_torch()
        total, seen = 0.0, 0
        for index in minibatches(len(x), self.batch_size, generator):
            batch = x[index].to(self.device_)
            batch_targets = targets[index].to(self.device_)
            onehot = torch.nn.functional.one_hot(batch_targets, self.n_classes_).float()
            optimizer.zero_grad(set_to_none=True)
            loss = self._elbo(batch, onehot, batch_targets, epoch)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(index)
            seen += len(index)
        return total / max(seen, 1)

    def _logits(self, x):
        return self.module_["classifier"](self._posterior_z(x)[0])

    def _monitor(self, x, targets, x_val, targets_val) -> float:
        torch = require_torch()
        # The ELBO is dominated by a 2,000-gene reconstruction term and keeps improving long
        # after the classifier stops, so selecting on it would pick a checkpoint that
        # reconstructs well and annotates worse. Select on the classification head only.
        total, errors, seen = 0.0, 0, 0
        for start in range(0, len(x_val), self.predict_chunk):
            batch = x_val[start : start + self.predict_chunk].to(self.device_)
            batch_targets = targets_val[start : start + self.predict_chunk].to(self.device_)
            logits = self._logits(batch)
            loss = torch.nn.functional.cross_entropy(logits, batch_targets)
            total += float(loss) * len(batch_targets)
            errors += int((logits.argmax(dim=1) != batch_targets).sum())
            seen += len(batch_targets)
        return self._selection_score(errors, total / max(seen, 1), seen)

    def _probabilities(self, x):
        torch = require_torch()
        return torch.softmax(self._logits(x), dim=1)

    def parameters(self) -> dict[str, object]:
        return {
            **super().parameters(),
            "n_latent": self.n_latent,
            "n_latent_u": self.n_latent_u,
            "classification_ratio": self.classification_ratio,
            "kl_warmup_epochs": self.kl_warmup_epochs,
            "adam_eps": self.adam_eps,
            "likelihood": "Gaussian with a learned per-gene log-variance on log1p(CP10k)",
            "latent_prior": "class-indexed p(z | u, c), u ~ N(0, I)",
            "label_prior": "uniform over the training classes",
            "unlabelled_branch": "not shipped; fit() only ever sees labelled reference rows",
            "confidence": "q(c | mu_z(x)) categorical posterior",
        }
