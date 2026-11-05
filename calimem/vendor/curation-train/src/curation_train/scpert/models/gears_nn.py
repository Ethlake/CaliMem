"""
GEARS — NATIVE port (Roohani, Huang & Leskovec, *Nat Biotech* 2024), reimplemented in plain PyTorch inside this
package. **No `cell-gears` / `torch_geometric` / legacy-env dependency** — it runs on the same modern torch as the
other baselines, on any common machine (CPU, A100/H100, a consumer GPU, or Blackwell); precision auto-detects (fp32
everywhere except where fp32 cuBLAS GEMM is unavailable — Blackwell sm_120 — which uses bf16). The architecture, both
graphs, the autofocus+direction loss, and the recipe are ported faithfully from the authors' source
(`gears/model.py`, `utils.py`, `pertdata.py`, `gears.py`); only the PyG `SGConv` and `Data`-batch plumbing are
reimplemented (`_SGConv` as a dense matmul, dense tensors) so we stay torch-only.

WHAT GEARS IS. A graph model for GENETIC perturbation (single + unseen combinations, e.g. Norman19). For each cell it
takes a control (basal) expression vector + a 0/1 perturbation flag per gene and predicts the post-perturbation
expression; Δ̂ = mean prediction − control mean. Two graphs inject inductive bias:
  • co-expression graph  — genes ↔ top-k |Pearson| on TRAIN control cells (drives a positional gene GNN);
  • GO graph             — genes ↔ top-k Jaccard of GO-term sets (drives the perturbation-embedding GNN, giving
                           GEARS its generalization to unseen perturbations).
The forward (gene embedding ⊕ 0.2·co-expr-GNN positional ⊕ summed GO-GNN perturbation embedding → shared MLP →
per-gene decoder → cross-gene MLP → + basal) is a line-by-line port of `GEARS_Model.forward`.

GO graph. Built from a `gene2go` pickle (`{gene_symbol: set(GO ids)}`) via vectorized Jaccard. The package ships one
at `data/gene2go.pkl` (found automatically), so the GO graph works out-of-the-box; override with `go_path=...` or the
`BIOTASK_GENE2GO` env var. If none is found, GEARS runs co-expression-only (the GO GNN degenerates to self-loops) —
still trains, but loses the GO-driven generalization; a warning is printed. Authors' copy:
https://dataverse.harvard.edu/api/access/datafile/6153417 (`gene2go.pkl`).

SCOPE. GEARS is genetic-combination-oriented (Norman19). It ignores covariates, so on the covariate-transfer
datasets (frangieh21/mcfaline23/jiang24) it pools across contexts — allowed, but norman19 is the intended use.

Recipe (GEARS's own, not the shared NN recipe): Adam(lr=1e-3, wd=5e-4), StepLR(step=1, γ=0.5), grad-clip 1.0,
autofocus loss Σ(pred−y)^4 over each perturbation's non-zero genes + direction loss, best weights by val loss on the
dataset's PRE-SPLIT val split, fixed `epochs` (default 20). Run via `run_baseline.py <ds> --model gears`.
"""
from __future__ import annotations
import os
import pickle
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import PerturbationModel, parse_combo

# gene2go pickle search path (authors' `gene2go.pkl`; keys = gene symbols, values = set of GO ids). Portable — no
# machine-specific paths: the env override, the copy shipped in the package's data/ dir, then the cwd.
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_GENE2GO_CANDIDATES = [
    os.environ.get("BIOTASK_GENE2GO", ""),               # explicit override
    os.path.join(_PKG_DIR, "data", "gene2go.pkl"),       # ships with the package
    "gene2go.pkl", "gene2go_all.pkl",                    # current working dir
]


# ─────────────────────────────────────────────────────────── graph construction ──
def _np_pearson_cor(x, y):
    """Column-wise Pearson correlation matrix (port of gears.utils.np_pearson_cor)."""
    xv = x - x.mean(axis=0)
    yv = y - y.mean(axis=0)
    xvss = (xv * xv).sum(axis=0)
    yvss = (yv * yv).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):        # zero-variance genes → nan, zeroed by caller
        result = np.matmul(xv.T, yv) / np.sqrt(np.outer(xvss, yvss))
    return np.maximum(np.minimum(result, 1.0), -1.0)


def _coexpress_edges(X_ctrl, k, threshold):
    """Co-expression graph from TRAIN control cells: per gene i, its top-(k+1) |Pearson| genes → edges j→i,
    weight |corr|, kept if > threshold. Port of gears.utils.get_coexpression_network_from_train."""
    out = np.abs(_np_pearson_cor(X_ctrl, X_ctrl))
    out[np.isnan(out)] = 0.0
    G = out.shape[0]
    idx = np.argsort(out, axis=1)[:, -(k + 1):]                      # per row i: top-(k+1) columns
    src, tgt, w = [], [], []
    for i in range(G):
        for j in idx[i]:
            v = out[i, j]
            if v > threshold:
                src.append(int(j)); tgt.append(int(i)); w.append(float(v))   # edge source j -> target i
    return np.asarray(src), np.asarray(tgt), np.asarray(w, dtype=np.float32)


def _go_edges(gene_list, gene2go, k, threshold=0.1):
    """GO graph via vectorized Jaccard of GO-term sets: per target gene, its top-(k+1) most GO-similar genes
    (Jaccard > threshold). Faithful to gears.utils.get_go_auto (edges kept if importance > 0.1, top-(k+1)/target),
    but vectorized (binary gene×term matrix; intersection = M·Mᵀ) instead of the O(G²) python loop."""
    import scipy.sparse as sp
    Gn = len(gene_list)
    gidx = {g: i for i, g in enumerate(gene_list)}
    term_id, rows, cols = {}, [], []
    for g in gene_list:
        s = gene2go.get(g)
        if not s:
            continue
        for t in s:
            ti = term_id.setdefault(t, len(term_id))
            rows.append(gidx[g]); cols.append(ti)
    if not rows:
        return np.array([]), np.array([]), np.array([], dtype=np.float32)
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(Gn, len(term_id)))
    inter = np.asarray((M @ M.T).todense())                          # (G,G) shared-term counts
    deg = np.asarray(M.sum(1)).ravel()                               # terms per gene
    union = deg[:, None] + deg[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(jac, 0.0)                                       # self-loops added later in gcn-norm
    jac[jac <= threshold] = 0.0
    src, tgt, w = [], [], []
    for t in range(Gn):                                             # per target gene t
        col = jac[:, t]
        nz = np.nonzero(col)[0]
        if len(nz) == 0:
            continue
        top = nz[np.argsort(col[nz])[::-1][:k + 1]]
        for s in top:
            src.append(int(s)); tgt.append(int(t)); w.append(float(col[s]))
    return np.asarray(src), np.asarray(tgt), np.asarray(w, dtype=np.float32)


def _gcn_norm_dense(src, tgt, w, N):
    """Symmetric GCN normalization with self-loops → DENSE Ŝ (N×N) s.t. Ŝ@x aggregates sources into targets:
    out[t] = Σ_s Ŝ[t,s] x[s], Ŝ = D^-1/2 (A+I) D^-1/2. Matches torch_geometric SGConv's gcn_norm (add_self_loops,
    fill_value=1, deg at the target index). Dense (not sparse) so the propagation is a plain matmul — which is what
    runs on Blackwell in bf16 (sparse/fp32 GEMM paths are unavailable there); N≈5.5k–15k → an N×N bf16 matrix is
    cheap (≤~0.5 GB)."""
    src = np.asarray(src, dtype=np.int64); tgt = np.asarray(tgt, dtype=np.int64)
    w = np.asarray(w, dtype=np.float32)
    loops = np.arange(N, dtype=np.int64)
    src = np.concatenate([src, loops]); tgt = np.concatenate([tgt, loops])
    w = np.concatenate([w, np.ones(N, dtype=np.float32)])
    deg = np.zeros(N, dtype=np.float64)
    np.add.at(deg, tgt, w)                                          # degree aggregated at target
    dinv = np.zeros(N, dtype=np.float64)
    nz = deg > 0
    dinv[nz] = deg[nz] ** -0.5
    norm = (dinv[src] * w * dinv[tgt]).astype(np.float32)
    S = np.zeros((N, N), dtype=np.float32)
    np.add.at(S, (tgt, src), norm)                                 # S[target, source]
    return torch.tensor(S)


# ────────────────────────────────────────────────────────────────── network ──
class _SGConv(nn.Module):
    """Simplified graph conv (Wu et al. 2019): Lin(Ŝ^K x). Torch-only reimpl of torch_geometric.nn.SGConv, with a
    DENSE Ŝ so the K-step propagation is a matmul (Blackwell-friendly in bf16)."""
    def __init__(self, in_dim, out_dim, K=1):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.K = K

    def forward(self, x, S):
        for _ in range(self.K):
            x = S @ x
        return self.lin(x)


class _MLP(nn.Module):
    """Port of gears.model.MLP: [Linear, BatchNorm1d, ReLU] blocks, last block linear (trailing BN+ReLU dropped)."""
    def __init__(self, sizes, batch_norm=True):
        super().__init__()
        layers = []
        for s in range(len(sizes) - 1):
            layers += [nn.Linear(sizes[s], sizes[s + 1]),
                       nn.BatchNorm1d(sizes[s + 1]) if batch_norm and s < len(sizes) - 1 else None,
                       nn.ReLU()]
        layers = [l for l in layers if l is not None][:-1]
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class _GEARSNet(nn.Module):
    """Line-by-line port of gears.model.GEARS_Model.forward, fed dense (basal, pert-flag) tensors instead of PyG
    Data batches, with the two graphs precomputed as sparse S_co / S_go."""
    def __init__(self, num_genes, S_co, S_go, hidden_size=64, num_go_gnn_layers=1,
                 num_gene_gnn_layers=1, decoder_hidden_size=16):
        super().__init__()
        self.num_genes = num_genes
        h = hidden_size
        self.register_buffer("S_co", S_co)          # dense Ŝ; cast with the model (.to(dtype)) so matmuls stay uniform
        self.register_buffer("S_go", S_go)

        self.pert_w = nn.Linear(1, h)
        self.gene_emb = nn.Embedding(num_genes, h, max_norm=True)
        self.pert_emb = nn.Embedding(num_genes, h, max_norm=True)
        self.emb_pos = nn.Embedding(num_genes, h, max_norm=True)
        self.emb_trans_v2 = _MLP([h, h, h])
        self.pert_fuse = _MLP([h, h, h])

        self.layers_emb_pos = nn.ModuleList([_SGConv(h, h, 1) for _ in range(num_gene_gnn_layers)])
        self.sim_layers = nn.ModuleList([_SGConv(h, h, 1) for _ in range(num_go_gnn_layers)])
        self.n_go_layers = num_go_gnn_layers

        self.recovery_w = _MLP([h, h * 2, h])
        self.indv_w1 = nn.Parameter(torch.rand(num_genes, h, 1))
        self.indv_b1 = nn.Parameter(torch.rand(num_genes, 1))
        self.cross_gene_state = _MLP([num_genes, h, h])
        self.indv_w2 = nn.Parameter(torch.rand(1, num_genes, h + 1))
        self.indv_b2 = nn.Parameter(torch.rand(1, num_genes))
        nn.init.xavier_normal_(self.indv_w1); nn.init.xavier_normal_(self.indv_b1)
        nn.init.xavier_normal_(self.indv_w2); nn.init.xavier_normal_(self.indv_b2)

        self.bn_emb = nn.BatchNorm1d(h)
        self.bn_pert_base = nn.BatchNorm1d(h)
        self.bn_pert_base_trans = nn.BatchNorm1d(h)

    def _graph_embed(self):
        """The batch-INDEPENDENT gene/GO graph block: base_emb (G,h) and pg (G,h). These depend only on the (frozen
        in eval) params + the fixed co-expression/GO graphs — NOT on x0 or pert — so in eval they are identical for
        every batch. Split out so _val_loss/predict_delta can compute them ONCE and reuse across all batches instead
        of recomputing the two dense GxG graph convs per batch (bit-identical: deterministic given fixed params)."""
        dev = self.emb_pos.weight.device
        G = self.emb_pos.num_embeddings
        idx = torch.arange(G, device=dev)
        emb = self.bn_emb(self.gene_emb(idx))                        # (G,h)
        base_emb = F.relu(emb)
        pos = self.emb_pos(idx)
        for i, layer in enumerate(self.layers_emb_pos):
            pos = layer(pos, self.S_co)
            if i < len(self.layers_emb_pos) - 1:
                pos = pos.relu()
        base_emb = base_emb + 0.2 * pos
        base_emb = self.emb_trans_v2(base_emb)                       # (G,h)
        pg = self.pert_emb(idx)                                      # (G,h)
        for i, layer in enumerate(self.sim_layers):
            pg = layer(pg, self.S_go)
            if i < self.n_go_layers - 1:
                pg = pg.relu()
        return base_emb, pg

    def forward(self, x0, pert, graph=None):
        """x0: (B,G) basal (control) expression; pert: (B,G) 0/1 perturbation flag. Returns (B,G) post-pert expr.
        `graph` = optional precomputed (base_emb (G,h), pg (G,h)) from _graph_embed(); recomputed each call when None
        (training). Passing the eval-time cache is bit-identical because the graph block is batch-independent."""
        B, G = x0.shape
        dev = x0.device
        base_emb, pg = self._graph_embed() if graph is None else graph
        base_emb = base_emb.unsqueeze(0).expand(B, G, -1).reshape(B, G, -1).clone()

        pert_sum = pert @ pg                                         # (B,h) sum of GO-emb over perturbed genes
        mask = pert.sum(1) > 0
        emb_total = torch.zeros(B, pg.shape[1], device=dev, dtype=base_emb.dtype)
        if mask.any():
            emb_total[mask] = self.pert_fuse(pert_sum[mask]).to(base_emb.dtype)
        base_emb = base_emb + emb_total.unsqueeze(1)                 # add per-cell pert vector to every gene
        base_emb = base_emb.reshape(B * G, -1)

        pe = self.pert_w(pert.reshape(B * G, 1))
        combined = self.bn_pert_base_trans(pe + base_emb)
        base_emb = F.relu(combined)
        base_emb = self.bn_pert_base(base_emb)
        base_emb = F.relu(base_emb)                                  # transform (ReLU)

        out = self.recovery_w(base_emb).reshape(B, G, -1)            # (B,G,h)
        out = (out.unsqueeze(-1) * self.indv_w1).sum(2) + self.indv_b1   # (B,G,1)

        cg = self.cross_gene_state(out.reshape(B, G))               # (B,h)
        cg = cg.repeat(1, G).reshape(B, G, -1)                      # (B,G,h)
        cross = torch.cat([out, cg], dim=2) * self.indv_w2          # (B,G,h+1)
        out = cross.sum(2) + self.indv_b2                           # (B,G)
        return out + x0


# ─────────────────────────────────────────────────────────────── loss (port) ──
def _gears_loss(pred, y, pert_labels, ctrl, dict_filter, direction_lambda=0.1):
    """Port of gears.utils.loss_fct: per perturbation, autofocus Σ(pred−y)^(2+γ) with γ=2 over its non-zero genes,
    plus direction Σ λ·(sign(y−ctrl)−sign(pred−ctrl))² ; averaged over the perturbations in the batch."""
    gamma = 2
    dev = pred.device
    loss = torch.zeros((), device=dev)
    perts = np.asarray(pert_labels)
    uniq = list(set(perts.tolist()))
    for p in uniq:
        pidx = torch.as_tensor(np.where(perts == p)[0], device=dev)
        if p != "control" and dict_filter is not None and p in dict_filter and len(dict_filter[p]) > 0:
            retain = torch.as_tensor(np.asarray(dict_filter[p]), device=dev, dtype=torch.long)
            pp = pred[pidx][:, retain]; yp = y[pidx][:, retain]; cr = ctrl[retain]
        else:
            pp = pred[pidx]; yp = y[pidx]; cr = ctrl
        loss = loss + torch.sum((pp - yp) ** (2 + gamma)) / pp.shape[0] / pp.shape[1]
        loss = loss + torch.sum(direction_lambda *
                                (torch.sign(yp - cr) - torch.sign(pp - cr)) ** 2) / pp.shape[0] / pp.shape[1]
    return loss / len(uniq)


# ───────────────────────────────────────────────────────────────── the model ──
class GEARSNN(PerturbationModel):
    def __init__(self, hidden_size=64, num_go_gnn_layers=1, num_gene_gnn_layers=1, decoder_hidden_size=16,
                 coexpress_k=20, coexpress_threshold=0.4, go_k=20, direction_lambda=0.1,
                 epochs=20, lr=1e-3, weight_decay=5e-4, batch_size=64, n_infer_samples=300,
                 num_de_for_val=20, seed=1, device=None, precision="auto", go_path=None):
        super().__init__()
        self.p = dict(hidden_size=hidden_size, num_go_gnn_layers=num_go_gnn_layers,
                      num_gene_gnn_layers=num_gene_gnn_layers, decoder_hidden_size=decoder_hidden_size,
                      coexpress_k=coexpress_k, coexpress_threshold=coexpress_threshold, go_k=go_k,
                      direction_lambda=direction_lambda, epochs=epochs, lr=lr, weight_decay=weight_decay,
                      batch_size=batch_size, n_infer_samples=n_infer_samples, num_de_for_val=num_de_for_val,
                      seed=seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.precision = precision
        self.go_path = go_path
        self.net = None

    def __setstate__(self, state):
        # See NNPerturbationModel.__setstate__: model.pkl is reloaded in a separate eval process, so
        # re-resolve the device to whatever GPU that process sees and move the net (dense S_co/S_go
        # buffers travel with it) there. Plain pickle has no map_location.
        self.__dict__.update(state)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if getattr(self, "net", None) is not None:
            self.net.to(self.device)

    # best-params hook (parallels the other NN baselines' .for_dataset)
    @classmethod
    def for_dataset(cls, name, device=None, precision="auto"):
        params = dict(GEARS_BEST_PARAMS.get(name, {}))
        return cls(device=device, precision=precision, **params)

    def _resolve_precision(self):
        """Portable precision (same rule as the other NN baselines): fp32 on CPU / pre-Blackwell GPUs; bf16 on
        Blackwell (sm_120, compute capability ≥ 12), whose fp32 cuBLAS GEMM is unavailable."""
        p = self.precision
        if p != "auto":
            return p
        if self.device == "cpu" or not torch.cuda.is_available():
            return "fp32"
        try:
            major, _ = torch.cuda.get_device_capability()
            return "bf16" if major >= 12 else "fp32"
        except Exception:
            return "fp32"

    # ---- gene2go loading (optional) ----
    def _load_gene2go(self, gene_list):
        paths = [self.go_path] if self.go_path else []
        paths += _GENE2GO_CANDIDATES
        for pth in paths:
            if pth and os.path.exists(pth):
                try:
                    with open(pth, "rb") as f:
                        g2g = pickle.load(f)
                    ov = len(set(gene_list) & set(g2g.keys()))
                    if ov > 0:
                        return g2g, pth
                except Exception:
                    continue
        return None, None

    # ---- fit ----
    def fit(self, adata, group_key="perturbation", control_label="control", covariate_keys=None,
            layer=None, val_adata=None):
        rng = np.random.RandomState(self.p["seed"])
        torch.manual_seed(self.p["seed"])
        self.genes_ = np.asarray(adata.var_names)
        gene_list = [str(g) for g in self.genes_]
        G = len(gene_list)
        gidx = {g: i for i, g in enumerate(gene_list)}

        def X_of(a):
            X = a.layers[layer] if layer else a.X
            return np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)

        perts = adata.obs[group_key].astype(str).values
        is_ctrl = perts == control_label
        X_ctrl = X_of(adata[is_ctrl])
        self.control_pool_ = X_ctrl.astype(np.float32)
        self.control_mean_ = {"__global__": self.control_pool_.mean(0)}
        ctrl_expr = torch.tensor(self.control_pool_.mean(0), device=self.device)

        # ---- graphs (dense Ŝ, cast with the net) ----
        src, tgt, w = _coexpress_edges(X_ctrl, self.p["coexpress_k"], self.p["coexpress_threshold"])
        S_co = _gcn_norm_dense(src, tgt, w, G)
        g2g, used = self._load_gene2go(gene_list)
        if g2g is not None:
            gs, gt, gw = _go_edges(gene_list, g2g, self.p["go_k"])
            S_go = _gcn_norm_dense(gs, gt, gw, G)
        else:
            warnings.warn("GEARS: no gene2go pickle found — running co-expression-only (GO GNN = self-loops). "
                          "Set go_path or drop gene2go.pkl in the dataset dir for the GO-driven variant.")
            S_go = _gcn_norm_dense(np.array([]), np.array([]), np.array([]), G)

        # ---- pert-flag one-hot table (train perturbations) ----
        def onehot(p):
            v = np.zeros(G, dtype=np.float32)
            for g in parse_combo(p):
                if g in gidx:
                    v[gidx[g]] = 1.0
            return v

        # ---- training pairs: each perturbed cell ← a random control (basal); controls = identity ----
        Xp = X_of(adata[~is_ctrl]).astype(np.float32)
        perts_p = perts[~is_ctrl]
        n_ctrl = len(self.control_pool_)
        basal_idx = rng.randint(0, n_ctrl, size=len(Xp))
        # per-perturbation loss filter: non-zero-mean genes (port of non_zeros_gene_idx)
        self.dict_filter_ = {}
        for p in np.unique(perts_p):
            rows = Xp[perts_p == p]
            nz = np.where(rows.mean(0) != 0)[0]
            self.dict_filter_[p] = nz
        oh_table = {p: onehot(p) for p in np.unique(perts_p)}

        # Fix #4: keep the FIXED expression tensors resident on `gstage` (= self.device when they fit) so the batch
        # loop gathers on-device and the per-batch `.to(self.device)` become no-ops. When too large to hold on the
        # GPU (e.g. jiang24's Xp ~90GB), `gstage` falls back to "cpu" and the `.to(self.device)` performs the original
        # per-batch copy. SAME values either way (bit-for-bit identical) — only the residency/transfer location differs.
        gstage = self.device
        if self.device != "cpu":
            need = Xp.nbytes + self.control_pool_.nbytes
            free = torch.cuda.mem_get_info()[0]
            if not (need < 0.7 * free and free - need > 20e9):
                gstage = "cpu"
                warnings.warn(f"GEARS fit: expression tensors ({need/1e9:.1f} GB) do not comfortably fit on the GPU "
                              f"({free/1e9:.1f} GB free); keeping them CPU-resident with per-batch transfer (safe, "
                              f"same result).", RuntimeWarning)
        # as_tensor (not tensor): on the CPU fallback it SHARES the numpy buffer instead of allocating a 2nd full
        # host copy (Xp stays alive via basal_idx/dict_filter), so GEARS doesn't double host RAM (~2x70GB on jiang24)
        # and OOM on smaller hosts where the other 4 baselines survive. On the GPU path it copies to device as before.
        y_t = torch.as_tensor(Xp, device=gstage)
        basal_t = torch.as_tensor(self.control_pool_, device=gstage)
        # control cells as identity examples (basal=y=itself, no pert) — same tensor as control_pool_, reuse it
        ctrl_y = basal_t

        self.net = _GEARSNet(G, S_co, S_go, hidden_size=self.p["hidden_size"],
                             num_go_gnn_layers=self.p["num_go_gnn_layers"],
                             num_gene_gnn_layers=self.p["num_gene_gnn_layers"],
                             decoder_hidden_size=self.p["decoder_hidden_size"]).to(self.device)
        self._dtype = torch.bfloat16 if self._resolve_precision() == "bf16" else torch.float32
        if self._dtype == torch.bfloat16:                            # only where fp32 GEMM is unavailable (Blackwell)
            self.net = self.net.to(torch.bfloat16)                   # elsewhere the net stays fp32
        opt = torch.optim.Adam(self.net.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"])
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)

        n = len(Xp)
        bs = self.p["batch_size"]
        val_pairs = self._val_pairs(val_adata, X_of, group_key, control_label, gidx, G, rng) if val_adata is not None else None
        best_val, best_state = np.inf, None

        for epoch in range(self.p["epochs"]):
            self.net.train()
            order = rng.permutation(n)
            # interleave a matched number of control-identity examples
            corder = rng.permutation(n_ctrl)
            ci = 0
            for s in range(0, n, bs):
                bidx = order[s:s + bs]
                if len(bidx) < 2:
                    continue
                x0 = basal_t[basal_idx[bidx]].to(self.device)       # Fix #4: no-op if gstage==device, else H2D copy
                y = y_t[bidx].to(self.device)
                pl = perts_p[bidx]
                oh = torch.tensor(np.stack([oh_table[p] for p in pl])).to(self.device)
                # add a slice of control-identity cells to this batch
                nc = min(len(bidx), n_ctrl - ci)
                if nc >= 2:
                    cids = corder[ci:ci + nc]; ci += nc
                    xc = ctrl_y[cids].to(self.device)               # Fix #4: no-op if gstage==device, else H2D copy
                    x0 = torch.cat([x0, xc]); y = torch.cat([y, xc])
                    oh = torch.cat([oh, torch.zeros(nc, G, device=self.device)])
                    pl = np.concatenate([pl, np.array([control_label] * nc)])
                opt.zero_grad()
                pred = self.net(x0.to(self._dtype), oh.to(self._dtype))
                loss = _gears_loss(pred.float(), y, pl, ctrl_expr, self.dict_filter_, self.p["direction_lambda"])
                loss.backward()
                nn.utils.clip_grad_value_(self.net.parameters(), 1.0)
                opt.step()
            sched.step()

            if val_pairs is not None:
                vl = self._val_loss(val_pairs, ctrl_expr)
                if vl < best_val:
                    best_val = vl
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self.fitted_ = True
        self._G = G
        self._gidx = gidx
        return self

    def _val_pairs(self, val_adata, X_of, group_key, control_label, gidx, G, rng):
        perts = val_adata.obs[group_key].astype(str).values
        mask = perts != control_label
        if mask.sum() == 0:
            return None
        Xv = X_of(val_adata[mask]).astype(np.float32)
        pv = perts[mask]
        basal = self.control_pool_[rng.randint(0, len(self.control_pool_), size=len(Xv))]
        oh = np.zeros((len(Xv), G), dtype=np.float32)
        for r, p in enumerate(pv):
            for g in parse_combo(p):
                if g in gidx:
                    oh[r, gidx[g]] = 1.0
        return (torch.tensor(basal), torch.tensor(Xv), oh, pv)

    @torch.no_grad()
    def _val_loss(self, val_pairs, ctrl_expr):
        self.net.eval()
        graph = self.net._graph_embed()                             # batch-independent graph block: compute once
        basal, Xv, oh, pv = val_pairs
        bs = self.p["batch_size"]
        tot, nb = 0.0, 0
        for s in range(0, len(Xv), bs):
            e = s + bs
            if e - s < 2:
                continue
            x0 = basal[s:e].to(self.device); y = Xv[s:e].to(self.device)
            o = torch.tensor(oh[s:e]).to(self.device)
            pred = self.net(x0.to(self._dtype), o.to(self._dtype), graph=graph)
            tot += _gears_loss(pred.float(), y, pv[s:e], ctrl_expr, self.dict_filter_, self.p["direction_lambda"]).item()
            nb += 1
        return tot / max(nb, 1)

    # ---- inference ----
    @torch.no_grad()
    def predict_delta(self, queries):
        assert self.fitted_, "call fit() first"
        self.net.eval()
        G = self._G
        cmean = self.control_mean_["__global__"]
        ns = self.p["n_infer_samples"]
        rng = np.random.RandomState(self.p["seed"] + 1)
        graph = self.net._graph_embed()                             # batch-independent graph block: compute once
        out = {}
        for q in queries:
            pert, _ = self._split_key(q)
            oh = np.zeros(G, dtype=np.float32)
            for g in parse_combo(str(pert)):
                if g in self._gidx:
                    oh[self._gidx[g]] = 1.0
            samp = self.control_pool_[rng.randint(0, len(self.control_pool_), size=ns)]
            x0 = torch.tensor(samp).to(self.device)
            o = torch.tensor(np.tile(oh, (ns, 1))).to(self.device)
            preds = []
            bs = 512
            for s in range(0, ns, bs):
                p = self.net(x0[s:s + bs].to(self._dtype), o[s:s + bs].to(self._dtype), graph=graph)
                preds.append(p.float().cpu().numpy())
            pred_mean = np.concatenate(preds).mean(0)
            out[q] = pred_mean - cmean                                # Δ̂ = mean prediction − control mean
        return out

    def _control_mean(self, cov):
        return self.control_mean_["__global__"]


# Per-dataset params. PerturBench tuned/evaluated GEARS ONLY on norman19 (genetic-combination), via the standalone
# GEARS IS in PerturBench's benchmark, but PerturBench runs it through the `gears` package (notebooks/neurips2025/
# gears/: run_gears -> GEARS.model_initialize + GEARS.train), NOT as a hydra model — so the EarlyStopping callback its
# other baselines use does not apply to GEARS. These hparams reproduce PerturBench's optuna-tuned GEARS config EXACTLY
# (final_evaluation.ipynb best_params; num_similar_genes_go_graph=go_k=25, num_similar_genes_co_express_graph=
# coexpress_k=15) + run_gears() defaults epochs=10, batch_size=32. GEARS's native recipe = fixed 10-epoch budget +
# StepLR(step=1, γ=0.5) + best-val checkpoint, no patience early-stop. The 3 covariate-transfer datasets have no
# PerturBench GEARS params (GEARS ignores covariates → context-blind), so they REUSE norman19's tuned hparams.
_GEARS_NORMAN19_TUNED = dict(hidden_size=384, num_go_gnn_layers=1, num_gene_gnn_layers=2, decoder_hidden_size=48,
                             coexpress_k=15, coexpress_threshold=0.31, go_k=25,
                             lr=3.863459970955458e-05, weight_decay=0.0009967351093758648, epochs=10, batch_size=32)
GEARS_BEST_PARAMS = {
    "norman19":   dict(_GEARS_NORMAN19_TUNED),
    "frangieh21": dict(_GEARS_NORMAN19_TUNED),
    "mcfaline23": dict(_GEARS_NORMAN19_TUNED),
    "jiang24":    dict(_GEARS_NORMAN19_TUNED),
}
