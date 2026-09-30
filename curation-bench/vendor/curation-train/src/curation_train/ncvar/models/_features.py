"""Featurizers for genomic windows.

Three representations, in increasing order of what they can express:

``kmer_counts``    composition only. No position, no allele. The gkm-SVM family's simplest form.
``onehot``         (4, L) indicator over ACGT. Position-aware; what a CNN convolves over.
``DNABertEmbedder`` mean-pooled DNABERT-6 embeddings, cached on disk per sequence.

A note on what none of them see. The window carries the ALT allele at its centre and the model
is never shown the REF window, so no featurizer here computes a ref/alt *delta*. That is a
deliberate restriction of the task: delta scoring is what the large track-based models
(DeepSEA, Enformer, Borzoi) do, and it requires a pretrained multi-track predictor this package
does not ship. `data.load.reference_sequence` reconstructs the reference window for anyone who
wants to build a delta featurizer on top; the shipped roster does not.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

BASES = "ACGT"
BASE_INDEX = {b: i for i, b in enumerate(BASES)}

#: Embeddings are a pure function of (checkpoint, revision, sequence, device), so they are
#: cached on disk keyed per sequence. A curation loop refits on overlapping subsets of the same
#: training rows; a cache keyed on the exact sequence list would miss every iteration and
#: re-embed thousands of windows it had already seen. Gitignored and reproducible -- a miss just
#: recomputes.
# VENDORED PATCH (curation-bench): the package tree is bind-mounted read-only inside the
# harness container, so the default in-package cache would be unwritable and every
# iteration would recompute embeddings. Honour CURATION_EMBEDDING_CACHE when set.
CACHE_DIR = Path(os.environ.get("CURATION_EMBEDDING_CACHE")
                 or Path(__file__).resolve().parent.parent / "data" / ".embedding_cache")


def _revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _kmer_vocabulary(k: int) -> dict[str, int]:
    """Canonical k-mers: a k-mer and its reverse complement share one column.

    DNA is double-stranded and these windows have no meaningful orientation, so counting a
    k-mer and its reverse complement separately doubles the feature count while adding no
    information -- and, at this sample size, doubles the number of coefficients to estimate.
    """
    vocab: dict[str, int] = {}
    for i in range(4 ** k):
        mer = "".join(BASES[(i >> (2 * j)) & 3] for j in reversed(range(k)))
        canonical = min(mer, _revcomp(mer))
        if canonical not in vocab:
            vocab[canonical] = len(vocab)
    return vocab


_VOCAB_CACHE: dict[int, dict[str, int]] = {}


def kmer_counts(sequences, k: int = 4) -> np.ndarray:
    """(n, n_canonical_kmers) counts, normalised to frequencies within each window."""
    if k not in _VOCAB_CACHE:
        _VOCAB_CACHE[k] = _kmer_vocabulary(k)
    vocab = _VOCAB_CACHE[k]
    sequences = np.asarray(sequences, dtype=str)
    out = np.zeros((len(sequences), len(vocab)), dtype=np.float32)
    for row, seq in enumerate(sequences):
        n = 0
        for i in range(len(seq) - k + 1):
            mer = seq[i : i + k]
            col = vocab.get(min(mer, _revcomp(mer)))
            if col is not None:
                out[row, col] += 1.0
                n += 1
        if n:
            out[row] /= n
    return out


def onehot(sequences) -> np.ndarray:
    """(n, 4, L) indicator over ACGT. An unknown base becomes an all-zero column."""
    sequences = np.asarray(sequences, dtype=str)
    length = len(sequences[0])
    out = np.zeros((len(sequences), 4, length), dtype=np.float32)
    for row, seq in enumerate(sequences):
        for col, base in enumerate(seq[:length]):
            i = BASE_INDEX.get(base)
            if i is not None:
                out[row, i, col] = 1.0
    return out


class DNABertEmbedder:
    """Mean-pooled DNABERT-6 embeddings, cached on disk per sequence.

    The checkpoint is a FROZEN part of the recipe: never fine-tuned, so a curation moves the
    head and nothing else. That is what keeps the PLM models honest instruments for a
    *curation* benchmark.

    DNABERT tokenises **overlapping 6-mers**, so a 501 bp window becomes 496 tokens and fits
    inside the model's 512-position limit without truncation.
    """

    def __init__(self, checkpoint: str, revision: str | None = None, device: str | None = None,
                 batch_size: int = 16, use_cache: bool = True, k: int = 6) -> None:
        self.checkpoint = checkpoint
        self.revision = revision
        self.device_requested = device
        self.batch_size = int(batch_size)
        self.use_cache = bool(use_cache)
        self.k = int(k)
        self._model = None
        self._tokenizer = None
        self.n_cache_hits_ = 0
        self._digest = __import__('hashlib').sha256()
        self.vectors_sha256_ = None
        self.n_cache_misses_ = 0
        # A pinned revision keys the cache, so a cache hit provably came from those weights even
        # when no model was loaded this run.
        self.resolved_revision_ = revision

    def device_kind(self) -> str:
        """'cpu' or 'cuda', from the REQUEST, before torch is imported or the cache consulted."""
        r = self.device_requested
        return "cuda" if r is not None and str(r).startswith("cuda") else "cpu"

    def _kmerize(self, sequence: str) -> str:
        k = self.k
        return " ".join(sequence[i : i + k] for i in range(len(sequence) - k + 1))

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
        kw = {"revision": self.revision} if self.revision else {}
        self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, **kw)
        # add_pooling_layer=False: the checkpoint's pooler is not used here (the pooled vector is
        # computed below from last_hidden_state) and a model advertised as frozen should not
        # carry weights that are re-initialised per process.
        self._model = AutoModel.from_pretrained(
            self.checkpoint, add_pooling_layer=False, **kw).eval().to(self.device_)
        self.dim_ = int(self._model.config.hidden_size)

    def _store_path(self) -> Path:
        """One store per (checkpoint, revision, TOKENISATION, device kind).

        `k` is in the key because it changes the input the model sees: DNABERT consumes
        overlapping k-mers, so a different k is a different tokenisation and therefore a
        different embedding for the same sequence. Keying only on the checkpoint would let a
        run with k=5 silently read vectors computed at k=6 -- a wrong number with correct-looking
        provenance, since the entries are keyed by sequence hash alone and would all hit.
        """
        slug = self.checkpoint.replace("/", "__")
        rev = f".{self.revision[:12]}" if self.revision else ""
        return CACHE_DIR / f"{slug}{rev}.k{self.k}.{self.device_kind()}.npz"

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
            # recompute. Deliberately broad -- a truncated archive raises zipfile.BadZipFile and
            # an empty one EOFError, neither of which derives from OSError/ValueError.
            return {}

    def _save_store(self, store: dict[str, np.ndarray]) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = self._store_path()
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        try:
            with open(tmp, "wb") as fh:
                np.savez(fh, keys=np.array(list(store), dtype=object).astype(str),
                         vecs=np.stack(list(store.values())).astype(np.float32))
            tmp.replace(path)
        except Exception:
            # Failing to WRITE a cache must never fail a run: the embeddings are already
            # computed and correct in memory. On Windows `replace` raises PermissionError if
            # another process holds the target, which the multi-GPU layout makes reachable.
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def embed(self, sequences) -> np.ndarray:
        sequences = np.asarray(sequences, dtype=str)
        store = self._load_store() if self.use_cache else {}
        keys = [self._key(s) for s in sequences]
        missing = sorted({k: s for k, s in zip(keys, sequences) if k not in store}.items())

        if missing:
            import torch
            self._load()
            miss_keys = [k for k, _ in missing]
            miss_seqs = [self._kmerize(s) for _, s in missing]
            with torch.no_grad():
                for start in range(0, len(miss_seqs), self.batch_size):
                    batch = miss_seqs[start : start + self.batch_size]
                    # Never run a batch of exactly one: batch size can change which kernel is
                    # selected, which would make a cached value depend on how many sequences
                    # happened to miss rather than on the cache key. Padding with a duplicate
                    # and discarding it costs one row.
                    padded = len(batch) == 1
                    if padded:
                        batch = batch * 2
                    enc = self._tokenizer(batch, return_tensors="pt", padding=True,
                                          truncation=True).to(self.device_)
                    hidden = self._model(**enc).last_hidden_state
                    # Mean over real tokens only, excluding padding and the [CLS]/[SEP] the
                    # tokenizer adds; including the specials would make the pooled vector depend
                    # on window length through the denominator.
                    mask = enc["attention_mask"].clone()
                    mask[:, 0] = 0
                    lengths = enc["attention_mask"].sum(dim=1) - 1
                    mask[torch.arange(mask.shape[0], device=mask.device), lengths] = 0
                    mask = mask.unsqueeze(-1).float()
                    pooled = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()
                    if padded:
                        pooled = pooled[:1]
                    for offset, vector in enumerate(pooled.astype(np.float32)):
                        store[miss_keys[start + offset]] = vector
            if self.use_cache:
                self._save_store(store)

        self.n_cache_hits_ += len(sequences) - len(missing)
        self.n_cache_misses_ += len(missing)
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
