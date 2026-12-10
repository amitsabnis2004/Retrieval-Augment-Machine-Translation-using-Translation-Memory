"""Test doubles."""
import hashlib

import numpy as np

from src.data.text import normalize


class FakeEncoder:
    """Deterministic encoder: equal normalized texts get equal unit vectors."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            seed = int.from_bytes(hashlib.sha256(normalize(t).encode("utf-8")).digest()[:8], "big")
            v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            out[i] = v / np.linalg.norm(v)
        return out
