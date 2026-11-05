"""
CPA — native port of `perturbench.modelcore.models.CPA` (Gaussian/MSE, mix-up & disentanglement removed) into our
PerturbationModel interface. Autoencode training with a disentangled, additive latent + an adversary that strips
perturbation/covariate information from the basal latent.

    z_basal   = VariationalEncoder(x)                          # rsample; qz for KL
    z         = z_basal + pert_network(pert) + Σ_k covars_emb[k](cov_k)     # additive composition
    x̂         = decoder(z)                                     # point prediction (softplus if softplus_output)
    recon     = MSE(x̂, x).sum(genes).mean(batch)
    kl        = KL(qz ‖ N(0,I)).sum(dim).mean(batch)
    adv       = CE(pert_adv(z_basal), pert) + Σ_k CE(covars_adv[k](z_basal), cov_k)     # soft-label CE
    penalty   = Σ ‖∂ logits.sum()/∂ z_basal‖²            (R1, adversary only)
    generative loss = recon + kl_weight·kl − adv_weight·adv          (min-max: encoder makes z_basal un-predictive)
    adversary  loss = adv_weight·adv + penalty_weight·penalty
Two Adam optimizers (generative vs adversary), warmup of `n_warmup_epochs` pure-AE epochs, then 1 generative step every
`adv_steps` batches (rest = adversary). val_loss = generative loss (no penalty). Inference = counterfactual (encode a
control cell → z_basal, add the target pert/cov, decode), inherited from NNPerturbationModel.

NOTE on precision: the R1 penalty uses a double backward. This works under the default `auto` precision (bf16 on
Blackwell, fp32 elsewhere). Explicit `precision="fp16"` (GradScaler + double-backward) is not supported for CPA — use
"bf16"/"fp32" if you need mixed precision on CPA.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .nn_common import NNPerturbationModel, MLP, VariationalEncoder


CPA_BEST_PARAMS = {
    "norman19":   dict(n_latent=128, hidden_dim=3328, n_layers_encoder=1, n_layers_pert_emb=2, n_layers_covar_emb=1,
                       adv_classifier_n_layers=2, adv_classifier_hidden_dim=776, dropout=0.2,
                       lr=6.844044407644798e-05, wd=1.6600312433505752e-07, kl_weight=19.756374864509844,
                       adv_weight=3.804798319367216, penalty_weight=1.8984251429709187, adv_steps=2,
                       n_warmup_epochs=15, max_epochs=500),
    "frangieh21": dict(n_latent=128, hidden_dim=4352, n_layers_encoder=1, n_layers_pert_emb=1, n_layers_covar_emb=1,
                       adv_classifier_n_layers=4, adv_classifier_hidden_dim=559, dropout=0.1,
                       lr=3.680992074544368e-05, wd=1.9023489520016998e-05, kl_weight=0.21855673778824847,
                       adv_weight=0.1853767280161523, penalty_weight=7.605167161204701, adv_steps=5,
                       n_warmup_epochs=20, max_epochs=400),
    "mcfaline23": dict(n_latent=64, hidden_dim=4352, n_layers_encoder=1, n_layers_pert_emb=2, n_layers_covar_emb=1,
                       adv_classifier_n_layers=1, adv_classifier_hidden_dim=281, dropout=0.30000000000000004,
                       lr=1.7339648673958316e-05, wd=2.346560291976718e-06, kl_weight=0.4194843985243823,
                       adv_weight=3.3267124584103804, penalty_weight=0.6115268823779908, adv_steps=3,
                       n_warmup_epochs=10, max_epochs=500, batch_size=8000),
    "jiang24":    dict(n_latent=512, hidden_dim=3328, n_layers_encoder=7, n_layers_pert_emb=2, n_layers_covar_emb=1,
                       adv_classifier_n_layers=1, adv_classifier_hidden_dim=537, dropout=0.30000000000000004,
                       lr=2.6302273130616072e-05, wd=3.693112285894233e-07, kl_weight=6.904783806453286,
                       adv_weight=1.4870029218495044, penalty_weight=2.8152900769395943, adv_steps=7,
                       n_warmup_epochs=5, max_epochs=400),
}


class CPANN(NNPerturbationModel):
    training_mode = "autoencode"
    # base defaults (perturbench model/cpa.yaml)
    n_latent = 128
    hidden_dim = 256
    n_layers_encoder = 3            # also sets decoder depth
    n_layers_pert_emb = 2
    n_layers_covar_emb = 1
    adv_classifier_hidden_dim = 128
    adv_classifier_n_layers = 2
    variational = True
    softplus_output = False
    elementwise_affine = False
    dropout = 0.1
    lr = 1e-5
    wd = 1e-8
    kl_weight = 1.0
    adv_weight = 1.0
    penalty_weight = 10.0
    adv_steps = 7
    n_warmup_epochs = 5
    use_adversary = True
    use_covariates = True

    @classmethod
    def for_dataset(cls, dataset, device=None, **overrides):
        hp = dict(CPA_BEST_PARAMS[dataset]); hp.update(overrides)
        return cls(device=device, **hp)

    # ---- architecture ----
    def _build_net(self, n_genes, n_perts, n_total_cov):
        L, H, d, ea = self.n_latent, self.hidden_dim, self.dropout, self.elementwise_affine
        # covariates with >1 level get an embedding + adversary (single-level covariates are dropped, per CPA)
        self._cov_use = [k for k in self.feat.covariate_keys
                         if self.use_covariates and len(self.feat.cov_levels[k]) > 1]
        net = nn.ModuleDict()
        net["encoder"] = VariationalEncoder(n_genes, H, L, self.n_layers_encoder, d)          # LN affine=True
        net["decoder"] = MLP(L, H, n_genes, self.n_layers_encoder, d)                          # LN affine=False
        net["pert_network"] = MLP(n_perts, H, L, self.n_layers_pert_emb, d, elementwise_affine=ea)
        net["pert_adv"] = MLP(L, self.adv_classifier_hidden_dim, n_perts, self.adv_classifier_n_layers, d,
                              elementwise_affine=ea)
        ce, ca = nn.ModuleDict(), nn.ModuleDict()
        for k in self._cov_use:
            nlev = len(self.feat.cov_levels[k])
            ce[k] = MLP(nlev, H, L, self.n_layers_covar_emb, d, elementwise_affine=ea)
            ca[k] = MLP(L, self.adv_classifier_hidden_dim, nlev, self.adv_classifier_n_layers, d,
                        elementwise_affine=ea)
        net["covars_emb"], net["covars_adv"] = ce, ca
        return net

    def _cov_slice(self, cov, k):
        s, e = self.feat.cov_slices[k]
        return cov[:, s:e]

    def _encode(self, x_in):
        return self.net["encoder"](x_in)            # (qz, z_basal)

    def _compose(self, z_basal, pert, cov):
        z = z_basal + self.net["pert_network"](pert)
        for k in self._cov_use:
            z = z + self.net["covars_emb"][k](self._cov_slice(cov, k))
        return z

    def _decode(self, z):
        out = self.net["decoder"](z)
        return F.softplus(out) if self.softplus_output else out

    def _forward(self, x_in, pert, cov):            # inference: control cells -> perturbed prediction
        _, z_basal = self._encode(x_in)
        return self._decode(self._compose(z_basal, pert, cov))

    # ---- losses ----
    def _adv_terms(self, z_basal, pert, cov, compute_penalty):
        if compute_penalty:
            z_basal = z_basal.detach().requires_grad_(True)
        with self._amp_ctx():
            pert_logits = self.net["pert_adv"](z_basal)
            cov_logits = [self.net["covars_adv"][k](z_basal) for k in self._cov_use]
        adv = F.cross_entropy(pert_logits.float(), pert)                       # soft-label CE (multi-hot target)
        for lg, k in zip(cov_logits, self._cov_use):
            adv = adv + F.cross_entropy(lg.float(), self._cov_slice(cov, k))
        penalty = z_basal.new_zeros((), dtype=torch.float32)
        if compute_penalty:
            for lg in [pert_logits] + cov_logits:                             # R1: ‖∂ logits.sum()/∂ z_basal‖²
                g = torch.autograd.grad(lg.float().sum(), z_basal, create_graph=True)[0]
                penalty = penalty + g.float().pow(2).mean()
        return adv, penalty

    def _gen_losses(self, x_in, pert, cov, x_tgt, with_adv):
        with self._amp_ctx():
            qz, z_basal = self._encode(x_in)
            pred = self._decode(self._compose(z_basal, pert, cov))
        recon = F.mse_loss(pred.float(), x_tgt, reduction="none").sum(-1).mean()       # sum genes, mean batch
        mu, var = qz.loc.float(), qz.scale.float().pow(2).clamp_min(1e-8)
        kl = (0.5 * (mu.pow(2) + var - 1.0 - var.log()).sum(-1)).mean()                # KL(qz ‖ N(0,I))
        adv = pred.new_zeros((), dtype=torch.float32)
        if with_adv and self.use_adversary:
            adv, _ = self._adv_terms(z_basal, pert, cov, compute_penalty=False)
        return recon, kl, adv, z_basal

    # ---- optimization ----
    def _configure_optimizers(self):
        gen = (list(self.net["encoder"].parameters()) + list(self.net["decoder"].parameters())
               + list(self.net["pert_network"].parameters()) + list(self.net["covars_emb"].parameters()))
        adv = list(self.net["pert_adv"].parameters()) + list(self.net["covars_adv"].parameters())
        og = torch.optim.Adam(gen, lr=self.lr, weight_decay=self.wd)
        oa = torch.optim.Adam(adv, lr=self.lr, weight_decay=self.wd)
        mk = lambda o: torch.optim.lr_scheduler.ReduceLROnPlateau(o, mode="min", factor=self.sched_factor,
                                                                  patience=self.sched_patience)
        return [(og, mk(og)), (oa, mk(oa))]

    def _backward_step(self, loss, opt):
        if self._use_scaler:
            self._scaler.scale(loss).backward(); self._scaler.step(opt); self._scaler.update()
        else:
            loss.backward(); opt.step()

    def _train_step(self, x_in, pert, cov, x_tgt, opts, batch_idx, epoch):
        (opt_g, _), (opt_a, _) = opts
        start_adv = self.use_adversary and (epoch > self.n_warmup_epochs)
        if not start_adv:                                   # warmup / no-adversary: pure AE (recon + kl)
            opt_g.zero_grad()
            recon, kl, _, _ = self._gen_losses(x_in, pert, cov, x_tgt, with_adv=False)
            self._backward_step(recon + self.kl_weight * kl, opt_g)
        elif batch_idx % self.adv_steps == 0:               # generative update: recon + kl_w·kl − adv_w·adv
            opt_g.zero_grad()
            recon, kl, adv, _ = self._gen_losses(x_in, pert, cov, x_tgt, with_adv=True)
            self._backward_step(recon + self.kl_weight * kl - self.adv_weight * adv, opt_g)
        else:                                               # adversary update: adv_w·adv + penalty_w·penalty
            opt_a.zero_grad()
            with torch.no_grad(), self._amp_ctx():                  # Fix #3: _adv_terms detaches z_basal anyway, so
                _, z_basal = self._encode(x_in)                     # skip building/retaining the discarded encoder graph
            adv, penalty = self._adv_terms(z_basal, pert, cov, compute_penalty=True)
            self._backward_step(self.adv_weight * adv + self.penalty_weight * penalty, opt_a)
        return 0.0

    def _val_loss(self, x_in, pert, cov, x_tgt):
        recon, kl, adv, _ = self._gen_losses(x_in, pert, cov, x_tgt, with_adv=self.use_adversary)
        total = recon + self.kl_weight * kl - self.adv_weight * adv
        B = len(x_tgt)
        return float(total) * B, B
