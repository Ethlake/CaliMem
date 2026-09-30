"""Featurizers. In this task the representation IS most of the model.

A finding worth stating up front, because it decides the whole roster. In a single-mutant DMS
assay each (position, amino-acid) pair occurs **exactly once**. Under this package's frozen
split the evaluation positions are disjoint from the training positions, so a feature indexed
by (position, amino-acid) gives every held-out variant a feature the model has never seen.
One-hot therefore cannot generalise here at all: every evaluation row is an all-zero vector,
so a ridge head returns its intercept for all of them and the prediction is a literal
constant. The scorer reports that through the `constant_prediction` guard rather than as a
number.

That is not a bug in the featurizer; it is the reason ProteinGym's supervised benchmark is
built on *embeddings*. `onehot` is kept here so the point stays demonstrable (a lever that
switches to a random-position split can be shown to restore it), but no shipped model uses it.

The rule every usable representation here obeys: **a feature must mean the same thing at a
residue the training set never covered.** Three are provided.

``onehot``                  position x amino-acid indicator. Degenerate under a
                            position-disjoint split. Not used by any shipped model.
``substitution_features``   position-*independent* chemistry: which amino acid was replaced by
                            which, how exchangeable that pair is under BLOSUM62, and how five
                            physicochemical scales shift. Transfers to unseen positions because
                            it never names one.
``esm2``                    mean-pooled residue embeddings from ESM-2 (Lin et al., *Science*
                            379:1123-1130, 2023). Transfers because it encodes the mutated
                            sequence in a continuous space learned from roughly 65M unique
                            natural protein sequences, so an unseen residue context still lands
                            near sequences the model has seen.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}

#: Embeddings are a pure function of (checkpoint, sequence), so they are cached on disk.
#:
#: The cache is keyed **per sequence**, not per call. That distinction is the difference
#: between a cache that helps and one that never fires: a curation loop refits on overlapping
#: subsets of the same training rows, so a cache keyed on the exact sequence list would miss on
#: every iteration and re-embed thousands of sequences it had already seen. Per-sequence keying
#: means the first run pays for the dataset once and every curated subset afterwards is a hit.
#:
#: Gitignored, and reproducible rather than precious -- a miss just recomputes.
# VENDORED PATCH (curation-bench): the package tree is bind-mounted read-only inside the
# harness container, so the default in-package cache would be unwritable and every
# iteration would recompute embeddings. Honour CURATION_EMBEDDING_CACHE when set.
CACHE_DIR = Path(os.environ.get("CURATION_EMBEDDING_CACHE")
                 or Path(__file__).resolve().parent.parent / "data" / ".embedding_cache")


def onehot(variants, wildtype_sequence: str) -> np.ndarray:
    """position x amino-acid indicator for the single substitution."""
    length = len(wildtype_sequence)
    out = np.zeros((len(variants.position), length * 20), dtype=np.float32)
    for row, (pos, aa) in enumerate(zip(variants.position, variants.mut_aa)):
        index = int(pos) - 1
        if 0 <= index < length and aa in AA_INDEX:
            out[row, index * 20 + AA_INDEX[aa]] = 1.0
    return out


#: BLOSUM62 (Henikoff & Henikoff, *PNAS* 89:10915-10919, 1992), in the matrix's own residue
#: order. Hardcoded rather than loaded from Biopython: it is a fixed published constant, and
#: inlining it keeps the featurizer reproducible without a bioinformatics dependency.
_BLOSUM_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""
BLOSUM62 = {
    (_BLOSUM_ORDER[i], _BLOSUM_ORDER[j]): float(v)
    for i, row in enumerate(_BLOSUM62_ROWS.strip().splitlines())
    for j, v in enumerate(row.split())
}

#: Five published per-residue scales. Each is a scalar property of an amino acid, so the
#: *change* in each on substitution is defined without reference to where in the chain it
#: happened -- which is the property that lets these features extrapolate.
AA_SCALES: dict[str, dict[str, float]] = {
    # Kyte & Doolittle, J. Mol. Biol. 157:105-132, 1982.
    "hydropathy": dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                                1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3])),
    # Residue volume, Zamyatnin, Annu. Rev. Biophys. Bioeng. 13:145-165, 1984 (cubic angstrom).
    "volume": dict(zip(AA, [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6,
                            166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0,
                            227.8, 193.6])),
    # Formal charge at pH 7; histidine partial, reflecting a pKa near physiological pH.
    "charge": dict(zip(AA, [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
    # Grantham, Science 185:862-864, 1974.
    "polarity": dict(zip(AA, [8.1, 5.5, 13.0, 12.3, 5.2, 9.0, 10.4, 5.2, 11.3, 4.9,
                              5.7, 11.6, 8.0, 10.5, 10.5, 9.2, 8.6, 5.9, 5.4, 6.2])),
    # Helix propensity, Pace & Scholtz, Biophys. J. 75:422-427, 1998 (kcal/mol; lower = more
    # helix-favouring). Proline's 3.16 is what makes it the classic structure-breaking mutation.
    "helix_propensity": dict(zip(AA, [0.0, 0.68, 0.69, 0.40, 0.54, 1.00, 0.61, 0.41, 0.26,
                                      0.21, 0.24, 0.65, 3.16, 0.39, 0.21, 0.50, 0.66, 0.61,
                                      0.49, 0.53])),
}

#: Column names of `substitution_features`, in order. Exposed so a run record can report which
#: feature a coefficient belongs to without recomputing the layout.
SUBSTITUTION_FEATURE_NAMES: tuple[str, ...] = tuple(
    [f"wt_{a}" for a in AA] + [f"mut_{a}" for a in AA] + ["blosum62"]
    + [f"{part}_{scale}" for scale in AA_SCALES for part in ("wt", "mut", "delta")]
    + ["relative_position"]
)


def substitution_features(variants) -> np.ndarray:
    """Position-independent chemistry of each substitution. Shape (n, 57).

    Layout, matching `SUBSTITUTION_FEATURE_NAMES`:

      * ``wt_*`` (20) and ``mut_*`` (20) -- which residue was replaced, and by what;
      * ``blosum62`` (1) -- exchangeability of the pair under BLOSUM62. High means evolution
        accepts this swap often, which is the single most informative scalar available without
        a language model;
      * ``{wt,mut,delta}_{scale}`` (15) -- each of the five scales at the original and the new
        residue, plus the change. The delta is what usually carries the signal (a large
        hydrophobicity swing in a buried position disrupts folding), while the absolute values
        let the model learn that some residues are intolerant wherever they sit;
      * ``relative_position`` (1) -- fractional position along the chain. Coarse structural
        context, since termini are systematically more tolerant than the interior, and it
        stays meaningful at a residue never seen because it names a region, not an index.

    Unknown residue letters (rare non-standard codes) contribute zeros for their one-hot and
    the scale mean for their properties, so a stray character degrades one row instead of
    raising.
    """
    n = len(variants.position)
    length = max(len(variants.wildtype_sequence), 1)
    scales = list(AA_SCALES)
    out = np.zeros((n, 41 + 3 * len(scales) + 1), dtype=np.float32)
    means = {s: float(np.mean(list(AA_SCALES[s].values()))) for s in scales}

    for row in range(n):
        wt = str(variants.wt_aa[row])
        mut = str(variants.mut_aa[row])
        if wt in AA_INDEX:
            out[row, AA_INDEX[wt]] = 1.0
        if mut in AA_INDEX:
            out[row, 20 + AA_INDEX[mut]] = 1.0
        out[row, 40] = BLOSUM62.get((wt, mut), 0.0)
        for k, scale in enumerate(scales):
            table = AA_SCALES[scale]
            wt_value = table.get(wt, means[scale])
            mut_value = table.get(mut, means[scale])
            out[row, 41 + 3 * k : 44 + 3 * k] = (wt_value, mut_value, mut_value - wt_value)
        out[row, -1] = float(variants.position[row]) / length
    return out


class ESM2Embedder:
    """Mean-pooled ESM-2 embeddings, cached on disk.

    The checkpoint is a FROZEN part of the recipe: it is never fine-tuned, and the curation
    cannot move it. That is what keeps `esm2_ridge` an honest instrument -- the only thing an
    agent changes is which labelled variants the ridge head is fitted on.
    """

    def __init__(self, checkpoint: str, device: str | None = None, batch_size: int = 32,
                 use_cache: bool = True, revision: str | None = None) -> None:
        self.checkpoint = checkpoint
        # A bare Hugging Face repo id is a MOVING reference. If `facebook/esm2_t12_35M_UR50D`
        # were re-uploaded, every embedding in this package would change and nothing in a stored
        # result would say so -- the cache key, the config hash and the provenance block would
        # all be identical. Pinning the commit makes the checkpoint identity explicit, and it is
        # recorded in every result so a reader can check which weights produced a number.
        self.revision = revision
        self.device_requested = device
        self.batch_size = int(batch_size)
        self.use_cache = bool(use_cache)
        self._model = None
        self._tokenizer = None
        self.n_cache_hits_ = 0
        self._digest = __import__('hashlib').sha256()
        self.vectors_sha256_ = None
        self.n_cache_misses_ = 0
        self.n_embed_calls_ = 0
        # When a revision is pinned, the cache STORE IS KEYED ON IT, so a cache hit provably came
        # from those weights even though no model was loaded this run. Seeding the resolved value
        # here is what makes the provenance survive a fully-cached run -- otherwise the field
        # that exists to identify the weights reads `null` in exactly the common case.
        self.resolved_revision_ = revision

    def _load(self):
        if self._model is not None:
            return
        # NOTE: this deliberately does NOT force HF_HUB_OFFLINE. An earlier version called
        # os.environ.setdefault("HF_HUB_OFFLINE", "1") here, which pins any process that has not
        # set the variable into offline mode -- so on a machine without this checkpoint already in
        # the Hugging Face cache the model could never be fetched, and the run died with an OSError
        # from deep inside transformers rather than anything a reader could act on. The embedding
        # cache that hides this locally is gitignored, so a fresh checkout hit it immediately: the
        # published "quick start" recipe simply did not run. Weight identity is guaranteed by the
        # pinned `revision` below, not by refusing the network. Air-gapped users can still export
        # HF_HUB_OFFLINE=1 themselves, and that choice is now theirs.
        from transformers import AutoModel, AutoTokenizer

        from ._torch import resolve_device
        self.device_ = resolve_device(self.device_requested)
        load_kwargs = {"revision": self.revision} if self.revision else {}
        self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, **load_kwargs)
        # `add_pooling_layer=False` matters for the FROZEN claim, not for the numbers. The ESM-2
        # checkpoint has no pretrained pooler, so `AutoModel` would build one and initialise it
        # at random -- differently on every load. Nothing here reads it (the pooled vector is
        # computed below from `last_hidden_state`), and dropping it was verified to leave
        # `last_hidden_state` bit-identical. But a model advertised as frozen should not contain
        # weights that change per process, so it is removed rather than merely unused.
        try:
            self._model = AutoModel.from_pretrained(self.checkpoint, add_pooling_layer=False,
                                                    **load_kwargs)
        except TypeError:  # older/newer transformers without the kwarg
            self._model = AutoModel.from_pretrained(self.checkpoint, **load_kwargs)
        self._model = self._model.eval().to(self.device_)
        self.dim_ = int(self._model.config.hidden_size)
        # Record which commit actually loaded, whether pinned or resolved from the local cache.
        self.resolved_revision_ = self.revision or self._resolve_cached_revision()

    def _resolve_cached_revision(self) -> str | None:
        """The commit the local HF cache currently has for this repo, if it can be read."""
        try:
            from huggingface_hub.constants import HF_HUB_CACHE
            ref = (Path(HF_HUB_CACHE) / f"models--{self.checkpoint.replace('/', '--')}"
                   / "refs" / "main")
            return ref.read_text(encoding="utf-8").strip() if ref.exists() else None
        except Exception:
            return None

    def device_kind(self) -> str:
        """'cpu' or 'cuda', from the REQUEST, without importing torch.

        Needed before the cache is consulted, which is before the model is ever loaded.
        `resolve_device` does the real validation later and raises if CUDA was asked for and is
        unavailable, so a wrong guess here can never survive into a stored embedding.
        """
        requested = self.device_requested
        return "cuda" if requested is not None and str(requested).startswith("cuda") else "cpu"

    def _store_path(self) -> Path:
        """One store per (checkpoint, device kind).

        The device is part of the key because CPU and GPU do not produce the same embedding.
        Measured over all 2,914 sequences held in both cache partitions: every single row differs,
        by up to 2.9e-06 per component (median row-max 7.2e-07). Small, but the
        frozen CPU recipe's guarantee is that a refit on identical data reproduces the number
        *exactly*, and a device-agnostic cache would break it in the most confusing possible
        way -- a CPU run silently served embeddings some earlier GPU run happened to compute
        first, with nothing in the result to say so.
        """
        slug = self.checkpoint.replace("/", "__")
        # A pinned revision is part of the key: different weights, different embeddings. When no
        # revision is pinned the key is repo-id only, which is the best that can be done before
        # the model is loaded -- the resolved commit is recorded in the result either way.
        rev = f".{self.revision[:12]}" if self.revision else ""
        return CACHE_DIR / f"{slug}{rev}.{self.device_kind()}.npz"

    @staticmethod
    def _key(sequence: str) -> str:
        return hashlib.sha256(sequence.encode()).hexdigest()

    def _load_store(self) -> dict[str, np.ndarray]:
        store = self._store_path()
        if not store.exists():
            return {}
        try:
            with np.load(store, allow_pickle=False) as handle:
                return dict(zip(handle["keys"].tolist(), handle["vecs"]))
        except Exception:
            # A corrupt or half-written store is a cache, not a source of truth: drop it and
            # recompute rather than failing a run over a derived file.
            #
            # Deliberately broad. The obvious narrow tuple (OSError, ValueError, KeyError) does
            # NOT cover the two most likely corruptions -- a truncated archive raises
            # zipfile.BadZipFile and an empty file raises EOFError, neither of which derives
            # from those. Since every possible outcome here is "recompute", enumerating
            # exception types buys nothing and risks missing one.
            return {}

    def _save_store(self, store: dict[str, np.ndarray]) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = self._store_path()
        # Write to a unique temp name and rename. Unique because several curation processes may
        # embed concurrently on a multi-GPU host; rename is atomic, so the loser of a race is
        # overwritten wholesale rather than interleaved, and its entries are simply recomputed.
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        try:
            with open(tmp, "wb") as fh:
                np.savez(fh, keys=np.array(list(store), dtype=object).astype(str),
                         vecs=np.stack(list(store.values())).astype(np.float32))
            tmp.replace(path)
        except Exception:
            # Failing to WRITE a cache must never fail a run -- the embeddings are already
            # computed and correct in memory. This is not hypothetical on the multi-GPU layout
            # the README recommends: on Windows `Path.replace` raises PermissionError if another
            # process has the target open, and a full disk raises OSError. Either way the right
            # behaviour is to keep the result and let the next run recompute.
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def embed(self, sequences: np.ndarray) -> np.ndarray:
        sequences = np.asarray(sequences, dtype=str)
        store = self._load_store() if self.use_cache else {}
        keys = [self._key(s) for s in sequences]
        missing = sorted({k: s for k, s in zip(keys, sequences) if k not in store}.items())

        if missing:
            import torch
            self._load()
            miss_keys = [k for k, _ in missing]
            miss_seqs = [s for _, s in missing]
            with torch.no_grad():
                for start in range(0, len(miss_seqs), self.batch_size):
                    batch = miss_seqs[start : start + self.batch_size]
                    # NEVER run a batch of exactly one. Measured on this package's data: batch
                    # sizes 2, 4, 8, 16 and 32 give bit-identical embeddings, and a sequence's
                    # position inside a batch does not matter -- but a batch of ONE takes a
                    # different kernel path and diverges by ~1.2e-06 on every component.
                    #
                    # That would make a cached value depend on cache HISTORY rather than on the
                    # cache key: the batches are formed from the MISSES, so if a run happens to
                    # be missing exactly one sequence (or leaves one in the final chunk), that
                    # sequence gets a subtly different vector than the same sequence computed in
                    # a full batch. Two runs on identical data would then disagree, which is
                    # precisely the byte-identical-refit guarantee this benchmark rests on.
                    #
                    # Padding with a duplicate and discarding it costs one extra row and makes
                    # the stored value a pure function of (checkpoint, sequence, device).
                    # Unconditional: `and self.batch_size > 1` would have left the guard off for
                    # embed_batch_size=1, which then writes batch-of-1 values under the SAME cache
                    # key as batch-of-32 values -- the exact contamination this exists to stop.
                    # Batch sizes 2..32 were measured bit-identical, so padding to 2 is canonical.
                    padded = len(batch) == 1
                    if padded:
                        batch = batch * 2
                    encoded = self._tokenizer(batch, return_tensors="pt",
                                              padding=True).to(self.device_)
                    hidden = self._model(**encoded).last_hidden_state
                    # Mask out padding AND the BOS/EOS tokens ESM adds, so the pooled vector is
                    # a mean over real residues only. Including the specials would make the
                    # value depend on sequence length through the denominator.
                    mask = encoded["attention_mask"].clone()
                    mask[:, 0] = 0
                    lengths = encoded["attention_mask"].sum(dim=1) - 1
                    mask[torch.arange(mask.shape[0], device=mask.device), lengths] = 0
                    mask = mask.unsqueeze(-1).float()
                    pooled = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()
                    if padded:
                        pooled = pooled[:1]
                    for offset, vector in enumerate(pooled.astype(np.float32)):
                        store[miss_keys[start + offset]] = vector
            if self.use_cache:
                self._save_store(store)

        # Cumulative over this embedder's lifetime, not per call. A model calls embed() twice --
        # once in fit(), once in predict() -- so a per-call counter would report only the second
        # and a result claiming "cache_hits" would silently describe half the work.
        self.n_cache_hits_ = getattr(self, "n_cache_hits_", 0) + len(sequences) - len(missing)
        self.n_cache_misses_ = getattr(self, "n_cache_misses_", 0) + len(missing)
        self.n_embed_calls_ = getattr(self, "n_embed_calls_", 0) + 1
        out = np.stack([store[k] for k in keys]).astype(np.float32)
        # Digest of the vectors this run actually consumed, in call order. The embedding store is
        # a derived cache: it is gitignored, keyed by (checkpoint, revision, sequence, device) and
        # rebuilt from the pinned commit on a fresh checkout, so it cannot silently drift. What it
        # previously lacked was AUDITABILITY -- nothing in a result recorded which vectors were
        # used, so a corrupted or hand-edited store produced a result indistinguishable from a
        # clean one. This digest is recorded in every result; two runs claiming the same
        # checkpoint and revision must agree on it.
        self._digest.update(out.tobytes())
        self.vectors_sha256_ = self._digest.hexdigest()
        return out
