"""Deterministic token embeddings for entities and relations.

Embeddings are fixed random projections seeded by a hash of the token
string: the same token always encodes to the same vector, across runs
and processes, with no learned parameters.  This is a supplied
representation, not a discovered one -- a stated limitation.
"""

from __future__ import annotations

import hashlib

import numpy as np


class HashEmbedder:
    def __init__(self, dim: int = 32) -> None:
        self.dim = int(dim)
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, token: str) -> np.ndarray:
        vec = self._cache.get(token)
        if vec is None:
            seed = int.from_bytes(
                hashlib.sha256(token.encode("utf-8")).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            vec = rng.normal(size=self.dim)
            vec /= np.linalg.norm(vec)
            self._cache[token] = vec
        return vec

    def embed_triple(self, subject: str, relation: str,
                     obj: str | None = None) -> np.ndarray:
        """Event vector for a triple (obj=None encodes a query)."""
        vec = self.embed("s:" + subject) + self.embed("r:" + relation)
        if obj is not None:
            vec = vec + self.embed("o:" + obj)
        return vec
