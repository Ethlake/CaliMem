"""
Biolord — native port of `perturbench.modelcore.models.BiolordStar` into our PerturbationModel interface. Disentangled
autoencoder: the cell's expression is encoded (with additive Gaussian noise) into an "unexplained" gene latent, while
the perturbation and each covariate type get their own latents (covariates as directly-learned free-parameter tables).
All latents are concatenated and decoded.

    gene_latent = gene_encoder(x) + noise·N(0,1)        # noise on every forward (train AND inference)
    pert_latent = pert_encoder(pert)
    cov_latents = [ lord_embedding[k][:, category(cell,k)]  for each covariate type k ]     # learned tables (L, C_k)
    x̂           = decoder([gene_latent, pert_latent, *cov_latents])       # (2+K)·L -> G, softplus
    loss = MSE(x̂, x).sum(genes).mean(batch)  +  penalty_weight · ‖cov_latents‖²        (autoencode)
Single Adam optimizer. Logged val_loss = reconstruction MSE only (drives early stopping). Inference = counterfactual
(gene_encoder is fed CONTROL expression; pert/cov latents supply the intervention).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .nn_common import NNPerturbationModel, MLP


BIOLORD_BEST_PARAMS = {
    "norman19":   dict(n_layers=1, encoder_width=2304, latent_dim=512, dropout=0.4, softplus_output=True,
                       lr=0.00016701245023478605, wd=0.00046077468143989676, penalty_weight=2621.3333751927075,
                       max_epochs=500, batch_size=1000),
    "frangieh21": dict(n_layers=1, encoder_width=5376, latent_dim=512, dropout=0.30000000000000004, softplus_output=True,
                       lr=2.643716468011295e-05, wd=3.8596437745886474e-08, penalty_weight=49.426728002719415,
                       max_epochs=400, batch_size=1000),
}
# no biolord config exists for jiang24 / mcfaline23 -> reuse frangieh21's params (per project decision)
BIOLORD_BEST_PARAMS["jiang24"] = dict(BIOLORD_BEST_PARAMS["frangieh21"])
BIOLORD_BEST_PARAMS["mcfaline23"] = dict(BIOLORD_BEST_PARAMS["frangieh21"], max_epochs=500)


class BiolordNN(NNPerturbationModel):
    training_mode = "autoencode"
    # base defaults (perturbench model/biolord.yaml)
    n_layers = 3
    encoder_width = 3072
    latent_dim = 32
    penalty_weight = 1.0
    noise = 0.1
    dropout = 0.1
    softplus_output = True
    batch_size = 1000

    @classmethod
    def for_dataset(cls, dataset, device=None, **overrides):
        hp = dict(BIOLORD_BEST_PARAMS[dataset]); hp.update(overrides)
        return cls(device=device, **hp)

    def _build_net(self, n_genes, n_perts, n_total_cov):
        L, W, d = self.latent_dim, self.encoder_width, self.dropout
        self._cov_keys = list(self.feat.covariate_keys)
        K = len(self._cov_keys)
        net = nn.ModuleDict()
        net["gene_encoder"] = MLP(n_genes, W, L, self.n_layers, d)
        net["pert_encoder"] = MLP(n_perts, W, L, self.n_layers, d)
        net["decoder"] = MLP((2 + K) * L, W, n_genes, self.n_layers, d)
        # one directly-learned latent table per covariate type: (L, n_categories), init N(0,1)
        net["lord"] = nn.ParameterDict({k: nn.Parameter(torch.randn(L, len(self.feat.cov_levels[k])))
                                        for k in self._cov_keys})
        return net

    def _cov_latents(self, cov):
        """Gather each covariate type's learned latent by the cell's active category -> (B, K·L)."""
        if not self._cov_keys:
            return cov.new_zeros((cov.shape[0], 0))
        parts = []
        for k in self._cov_keys:
            s, e = self.feat.cov_slices[k]
            idx = cov[:, s:e].argmax(1)                       # active category index
            parts.append(self.net["lord"][k].t()[idx])        # (B, L)
        return torch.cat(parts, -1)

    def _forward_pen(self, x, pert, cov):
        with self._amp_ctx():
            gene_l = self.net["gene_encoder"](x)
            gene_l = gene_l + self.noise * torch.randn_like(gene_l)     # additive noise (always)
            pert_l = self.net["pert_encoder"](pert)
            cov_l = self._cov_latents(cov)                             # fp32 (gathered Parameter)
            z = torch.cat([gene_l, pert_l, cov_l.to(gene_l.dtype)], -1)
            out = self.net["decoder"](z)
            pred = F.softplus(out) if self.softplus_output else out
        penalty = (cov_l.float() ** 2).sum()                          # covariate-latent L2 (summed over batch+features)
        return pred, penalty

    def _forward(self, x_in, pert, cov):                              # inference: control cells -> perturbed
        return self._forward_pen(x_in, pert, cov)[0]

    def _batch_loss(self, x_in, pert, cov, x_tgt):                    # autoencode: x_in == x_tgt == the cell
        pred, penalty = self._forward_pen(x_tgt, pert, cov)
        recon = F.mse_loss(pred.float(), x_tgt, reduction="none").sum(-1).mean()
        return recon + self.penalty_weight * penalty

    def _val_loss(self, x_in, pert, cov, x_tgt):                      # logged val_loss = recon MSE only (per spec)
        pred, _ = self._forward_pen(x_tgt, pert, cov)
        recon = F.mse_loss(pred.float(), x_tgt, reduction="none").sum(-1).mean()
        return float(recon) * len(x_tgt), len(x_tgt)
