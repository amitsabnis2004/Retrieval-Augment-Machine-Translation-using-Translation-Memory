"""Alignment scores between the two sides of a pair."""
import hashlib
import os
import time
from pathlib import Path

import numpy as np

# Pairs encoded per call. Bounds memory: review2 scores about 2 million pairs, and two full
# (n, 768) float32 matrices plus their product would need about 18 GB. Fixed, so results are
# deterministic.
CHUNK = 50_000


def _load_part(path: Path, n: int) -> np.ndarray | None:
    """Saved scores, or None if missing or damaged (a crash can leave a broken file)."""
    try:
        s = np.load(path)
    except (OSError, ValueError, EOFError):
        return None
    return s if s.shape == (n,) and np.isfinite(s).all() else None


def _save_part(path: Path, scores: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, scores)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def align_scores(pairs: list[dict], encoder, chunk: int = CHUNK, checkpoint: Path | None = None,
                 pause: float = 0.0) -> np.ndarray:
    """Row-wise cosine of encoded source_text and target_text, computed `chunk` pairs at a time.

    With `checkpoint`, each chunk is saved under a hash of its text, so a rerun skips finished
    chunks. `pause` is the idle time in seconds after each computed chunk.
    """
    out = np.zeros((len(pairs),), dtype=np.float32)
    if checkpoint is not None:
        checkpoint.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(pairs), chunk):
        part = pairs[start:start + chunk]
        path = None
        if checkpoint is not None:
            h = hashlib.sha256()
            for p in part:
                h.update(f"{p['source_text']}\t{p['target_text']}\n".encode("utf-8"))
            path = checkpoint / f"{h.hexdigest()[:32]}.npy"
            saved = _load_part(path, len(part))
            if saved is not None:
                out[start:start + len(part)] = saved
                continue
        a = encoder.encode([p["source_text"] for p in part])
        b = encoder.encode([p["target_text"] for p in part])
        out[start:start + len(part)] = np.einsum("ij,ij->i", a, b)
        if path is not None:
            _save_part(path, out[start:start + len(part)])
            print(f"align {start + len(part):,}/{len(pairs):,}", flush=True)
        if pause:
            time.sleep(pause)
    return out
