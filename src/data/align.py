"""Alignment scores between the two sides of a pair."""
import numpy as np

# Pairs encoded per call. Bounds memory: review2 scores about 2 million pairs, and two full
# (n, 768) float32 matrices plus their product would need about 18 GB. Fixed, so results are
# deterministic.
CHUNK = 50_000


def align_scores(pairs: list[dict], encoder, chunk: int = CHUNK) -> np.ndarray:
    """Row-wise cosine of encoded source_text and target_text, computed `chunk` pairs at a time."""
    out = np.zeros((len(pairs),), dtype=np.float32)
    for start in range(0, len(pairs), chunk):
        part = pairs[start:start + chunk]
        a = encoder.encode([p["source_text"] for p in part])
        b = encoder.encode([p["target_text"] for p in part])
        out[start:start + len(part)] = np.einsum("ij,ij->i", a, b)
    return out
