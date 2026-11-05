"""
LatentAdditive — native port of `perturbench.modelcore.models.LatentAdditive` into our PerturbationModel interface.

Architecture (verified from PerturBench source):
    z_control   = gene_encoder(control_expression [⊕ covariates if inject_encoder])   # (B, latent_dim)
    z_pert      = pert_encoder(perturbation_multihot)                                  # (B, latent_dim)
    z_perturbed = z_control + z_pert                                                   # ★ additive in latent
    output      = decoder(z_perturbed [⊕ covariates if inject_decoder])               # (B, n_genes)
    output      = softplus(output)          if softplus_output
Loss = MSE(output, observed_perturbed_expression). Trained under the frozen recipe in nn_common.NNPerturbationModel.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

from .nn_common import NNPerturbationModel, MLP


# per-dataset best-params (verified from perturbench neurips2025 configs; merged over model/latent_additive.yaml)
LATENT_BEST_PARAMS = {
    "norman19":   dict(n_layers=1, encoder_width=4352, latent_dim=512, dropout=0.1, softplus_output=True,
                       inject_covariates_encoder=False, inject_covariates_decoder=False,
                       lr=9.26032087722284e-05, wd=2.1800340376209524e-08, max_epochs=500),
    "frangieh21": dict(n_layers=1, encoder_width=2304, latent_dim=256, dropout=0.30000000000000004, softplus_output=True,
                       inject_covariates_encoder=True, inject_covariates_decoder=True,
                       lr=0.00052308363076951, wd=1.564792695502722e-07, max_epochs=400),
    "mcfaline23": dict(n_layers=1, encoder_width=4352, latent_dim=256, dropout=0.1, softplus_output=True,
                       inject_covariates_encoder=True, inject_covariates_decoder=True,
                       lr=0.00046952967507921957, wd=3.348258680704949e-08, max_epochs=500, batch_size=8000),
    "jiang24":    dict(n_layers=4, encoder_width=2304, latent_dim=64, dropout=0.30000000000000004, softplus_output=True,
                       inject_covariates_encoder=True, inject_covariates_decoder=True,
                       lr=5.651369387154785e-05, wd=5.768768409829649e-10, max_epochs=400),
}


class LatentAdditiveNN(NNPerturbationModel):
    # defaults (base latent_additive.yaml); a dataset's best-params override these via **hp
    n_layers = 3
    encoder_width = 3072
    latent_dim = 160
    dropout = 0.1
    softplus_output = True
    inject_covariates_encoder = True
    inject_covariates_decoder = True
    sparse_additive_mechanism = False

    @classmethod
    def for_dataset(cls, dataset, device=None, **overrides):
        hp = dict(LATENT_BEST_PARAMS[dataset]); hp.update(overrides)
        return cls(device=device, **hp)

    def _build_net(self, n_genes, n_perts, n_total_cov):
        d = self.dropout
        enc_in = n_genes + (n_total_cov if self.inject_covariates_encoder else 0)
        dec_in = self.latent_dim + (n_total_cov if self.inject_covariates_decoder else 0)
        net = torch.nn.ModuleDict({
            "gene_encoder": MLP(enc_in, self.encoder_width, self.latent_dim, self.n_layers, d),
            "pert_encoder": MLP(n_perts, self.encoder_width, self.latent_dim, self.n_layers, d),
            "decoder":      MLP(dec_in, self.encoder_width, n_genes, self.n_layers, d),
        })
        return net

    def _forward(self, control, pert, cov):
        enc_in = torch.cat([control, cov], dim=1) if self.inject_covariates_encoder and cov.shape[1] else control
        z = self.net["gene_encoder"](enc_in) + self.net["pert_encoder"](pert)      # additive in latent
        if self.inject_covariates_decoder and cov.shape[1]:
            z = torch.cat([z, cov], dim=1)
        out = self.net["decoder"](z)
        return F.softplus(out) if self.softplus_output else out
