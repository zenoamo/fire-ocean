"""Deterministic token embeddings for entities and relations.

Embeddings are fixed random projections seeded by a hash of the token
string: the same token always encodes to the same vector, across runs
and processes, with no learned parameters.  This is a supplied
representation, not a discovered one -- a stated limitation.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np


class HashEmbedder:
    """Hash-seeded unit vectors, LRU-cached up to ``cache_size``.

    The cache is bounded so long-running ingestion of unbounded
    vocabularies cannot grow memory without limit; eviction only
    costs a recompute, vectors are deterministic.
    """

    def __init__(self, dim: int = 32,
                 cache_size: int = 100_000) -> None:
        if int(dim) < 1:
            raise ValueError("dim must be >= 1")
        if int(cache_size) < 1:
            raise ValueError("cache_size must be >= 1")
        self.dim = int(dim)
        self.cache_size = int(cache_size)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def embed(self, token: str) -> np.ndarray:
        """Unit vector for ``token`` (same token, same vector)."""
        vec = self._cache.get(token)
        if vec is not None:
            self._cache.move_to_end(token)
            return vec
        seed = int.from_bytes(
            hashlib.sha256(token.encode("utf-8")).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=self.dim)
        vec /= np.linalg.norm(vec)
        self._cache[token] = vec
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return vec

    def embed_triple(self, subject: str, relation: str,
                     obj: str | None = None) -> np.ndarray:
        """Event vector for a triple (obj=None encodes a query)."""
        vec = self.embed("s:" + subject) + self.embed("r:" + relation)
        if obj is not None:
            vec = vec + self.embed("o:" + obj)
        return vec
