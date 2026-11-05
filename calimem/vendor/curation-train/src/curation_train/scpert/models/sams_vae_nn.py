"""
SAMS-VAE — native port of `perturbench.modelcore.models.SparseAdditiveVAE` (Bereket & Karaletsos, NeurIPS 2023) into
our PerturbationModel interface. Sparse Additive Mechanism Shift VAE: a global learnable per-(pert, latent) mask gates
per-perturbation latent effects that sum additively into each cell's shift; a basal VAE encodes the residual.

    m           = gumbel_softmax_bernoulli(sigmoid(m_logits))            # (P,L) hard 0/1, straight-through
    for each active (cell,pert): e ~ q_e(·| m_row, pert_row)             # effect encoder (BaseEncoder)
    z_p[cell]   = Σ_active  m_row ⊙ e                                    # sparse additive mechanism shift  (B,L)
    z_basal     = q_z(·| [x(+cov), z_p]).rsample()  (train)  |  N(0,I).sample()  (inference)
    x̂           = decoder(z_basal + z_p (+cov))                          # softplus
    loss = recon(sum-genes,mean-batch)  +  KL_z  +  KL_e·adj  +  KL_m·(batch/global freq)      (= −ELBO)

Single Adam optimizer. VAEs are fp16-unstable, so PerturBench trains SAMS at precision:32 — with `precision="auto"`
this port uses fp32 on non-Blackwell machines and bf16 (fp32 range) on Blackwell; distribution math is done in fp32.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .nn_common import NNPerturbationModel, MLP, BaseEncoder, gumbel_softmax_bernoulli


SAMS_BEST_PARAMS = {   # the 'sams' (full) variant
    "norman19":   dict(n_layers_encoder_x=1, n_layers_encoder_e=3, n_layers_decoder=2, hidden_dim_x=3584,
                       latent_dim=128, dropout=0.4, mask_prior_probability=0.11384202578456981,
                       lr=3.0263552583537424e-05, wd=4.244962253886731e-09, generative_counterfactual=False,
                       max_epochs=500, batch_size=256, seed=137),
    "frangieh21": dict(n_layers_encoder_x=1, n_layers_encoder_e=5, n_layers_decoder=3, hidden_dim_x=4096,
                       latent_dim=24, dropout=0.1, mask_prior_probability=0.012572644354323684,
                       lr=5.182988883689651e-07, wd=7.422084694841772e-10, generative_counterfactual=False,
                       max_epochs=400, batch_size=256, seed=137),
    "mcfaline23": dict(n_layers_encoder_x=5, n_layers_encoder_e=4, n_layers_decoder=3, hidden_dim_x=3328,
                       latent_dim=128, dropout=0.1, mask_prior_probability=0.018435146998978795,
                       lr=3.6723171184888935e-06, wd=2.569943996675991e-07, generative_counterfactual=True,
                       inject_covariates_encoder=True, inject_covariates_decoder=True,  # BUG1 fix: reference mcfaline23 config has these True (dropped in port)
                       max_epochs=400, batch_size=256, seed=137),
    "jiang24":    dict(n_layers_encoder_x=3, n_layers_encoder_e=5, n_layers_decoder=3, hidden_dim_x=3328,
                       latent_dim=64, dropout=0.5, mask_prior_probability=0.20684484580190832,
                       lr=7.594588526179077e-06, wd=1.5915315253373636e-08, generative_counterfactual=True,
                       inject_covariates_encoder=True, inject_covariates_decoder=True,  # BUG1 fix: reference jiang24 config has these True (dropped in port)
                       max_epochs=400, batch_size=256, seed=137),
}


class SAMSVAENN(NNPerturbationModel):
    training_mode = "autoencode"
    # base defaults (perturbench model/sams_vae.yaml)
    n_layers_encoder_x = 5
    n_layers_encoder_e = 3
    n_layers_decoder = 4
    hidden_dim_x = 2332
    latent_dim = 55
    dropout = 0.2
    mask_prior_probability = 0.01
    softplus_output = True
    inject_covariates_encoder = False
    inject_covariates_decoder = False
    disable_sparsity = False
    disable_e_dist = False
    generative_counterfactual = False
    lr = 8.184599223121104e-05
    wd = 2.4153279969771546e-05
    batch_size = 256
    seed = 137

    @classmethod
    def for_dataset(cls, dataset, device=None, **overrides):
        hp = dict(SAMS_BEST_PARAMS[dataset]); hp.update(overrides)
        return cls(device=device, **hp)

    # ---- architecture ----
    def _build_net(self, n_genes, n_perts, n_total_cov):
        L, Hx, d = self.latent_dim, self.hidden_dim_x, self.dropout
        enc_x_in = (n_genes + (n_total_cov if self.inject_covariates_encoder else 0)) + L   # [x(+cov), z_p]
        enc_e_in = (n_perts if self.disable_sparsity else L + n_perts)                       # [m_row, pert]
        dec_in = L + (n_total_cov if self.inject_covariates_decoder else 0)
        net = nn.ModuleDict()
        net["encoder_x"] = BaseEncoder(enc_x_in, Hx, L, self.n_layers_encoder_x)
        net["encoder_e"] = BaseEncoder(enc_e_in, Hx, L, self.n_layers_encoder_e)
        net["decoder"] = MLP(dec_in, Hx, n_genes, self.n_layers_decoder, d)
        net["params"] = nn.ParameterDict({"m_logits": nn.Parameter(-torch.ones((n_perts, L)))})
        # per-perturbation training frequency (normalizes the effect/mask KL); moved to device at use
        self._pert_freq = torch.as_tensor(self.feat.pert_all.sum(0)).float()
        return net

    # ---- SAMS forward ----
    def _sams_forward(self, x, pert, cov, inference):
        B, dev, L = x.shape[0], x.device, self.latent_dim
        with self._amp_ctx():
            m_logits = self.net["params"]["m_logits"]
            m = torch.ones_like(m_logits) if self.disable_sparsity \
                else gumbel_softmax_bernoulli(torch.sigmoid(m_logits))                 # (P,L)
            active_b, active_p = torch.where(pert.bool())
            z_p = torch.zeros((B, L), device=dev)
            e_mu = e_logvar = e_t = None
            if active_b.numel() > 0:
                m_t = m[active_p]                                                      # (A,L)
                pert_exp = pert[active_b]                                              # (A,P)
                enc_e_in = pert_exp if self.disable_sparsity else torch.cat([m_t, pert_exp], -1)
                e_mu, e_logvar = self.net["encoder_e"](enc_e_in)
                if self.disable_e_dist:
                    e_t = e_mu
                else:
                    e_std = torch.exp(0.5 * e_logvar.float()).clamp_min(1e-8)
                    e_t = e_mu.float() + e_std * torch.randn_like(e_std)               # rsample
                z_p = z_p.index_add(0, active_b, (m_t.float() * e_t))
            x_enc = torch.cat([x, cov], -1) if (self.inject_covariates_encoder and cov.shape[1]) else x
            z_mu, z_logvar = self.net["encoder_x"](torch.cat([x_enc, z_p.to(x_enc.dtype)], -1))
            if inference:
                z_basal = torch.randn_like(z_mu.float())
            else:
                z_std = torch.exp(0.5 * z_logvar.float()).clamp_min(1e-8)
                z_basal = z_mu.float() + z_std * torch.randn_like(z_std)
            z = z_basal + z_p
            if self.inject_covariates_decoder and cov.shape[1]:
                z = torch.cat([z, cov], -1)
            out = self.net["decoder"](z.to(next(self.net["decoder"].parameters()).dtype))
            pred = F.softplus(out) if self.softplus_output else out
        return dict(pred=pred, z_mu=z_mu, z_logvar=z_logvar, z_basal=z_basal, m=m,
                    e_mu=e_mu, e_logvar=e_logvar, e_t=e_t, active_b=active_b)

    @staticmethod
    def _kl_mc(sample, mu, logvar):
        """log q(sample | mu, exp(logvar/2)) − log N(sample | 0,1), summed over last dim. fp32."""
        sample, mu, logvar = sample.float(), mu.float(), logvar.float()
        var = torch.exp(logvar).clamp_min(1e-8)
        log_q = -0.5 * logvar - 0.5 * (sample - mu) ** 2 / var
        log_p = -0.5 * sample ** 2
        return (log_q - log_p).sum(-1)

    def _kld(self, out, pert, B, dev):
        freq = self._pert_freq.to(dev)
        term1 = self._kl_mc(out["z_basal"], out["z_mu"], out["z_logvar"]).mean()                 # basal z
        term2 = torch.zeros((), device=dev)
        if out["e_t"] is not None and not self.disable_e_dist:                                    # effect e
            kl_e = self._kl_mc(out["e_t"], out["e_mu"], out["e_logvar"])                          # (A,)
            per_cell = torch.zeros(B, device=dev).index_add(0, out["active_b"], kl_e)
            adj = 1.0 / (pert.float() @ freq)
            adj[torch.isinf(adj)] = 0.0
            term2 = (per_cell * adj).mean()
        term3 = torch.zeros((), device=dev)
        if not self.disable_sparsity:                                                             # mask m
            probs = torch.sigmoid(self.net["params"]["m_logits"].float()).clamp(1e-6, 1 - 1e-6)
            m = out["m"].float()
            prior = torch.full_like(probs, self.mask_prior_probability).clamp(1e-6, 1 - 1e-6)
            q_lp = (m * probs.log() + (1 - m) * (1 - probs).log()).sum(-1)
            p_lp = (m * prior.log() + (1 - m) * (1 - prior).log()).sum(-1)
            term3 = ((q_lp - p_lp) * (pert.float().sum(0) / freq.clamp_min(1))).sum() / B
        return term1 + term2 + term3

    # ---- interface hooks ----
    def _forward(self, x_in, pert, cov):                 # inference: control cells -> perturbed prediction
        return self._sams_forward(x_in, pert, cov, inference=self.generative_counterfactual)["pred"]

    def _elbo_loss(self, x, pert, cov, x_tgt):
        out = self._sams_forward(x, pert, cov, inference=False)
        recon = F.mse_loss(out["pred"].float(), x_tgt, reduction="none").sum(-1).mean()           # sum genes, mean batch
        kld = self._kld(out, pert, x.shape[0], x.device)
        return recon + kld

    def _batch_loss(self, x_in, pert, cov, x_tgt):       # autoencode: x_in == x_tgt == the cell
        return self._elbo_loss(x_tgt, pert, cov, x_tgt)

    def _val_loss(self, x_in, pert, cov, x_tgt):
        loss = float(self._elbo_loss(x_tgt, pert, cov, x_tgt).detach())
        B = len(x_tgt)
        return loss * B, B
