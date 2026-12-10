"""FAISS HNSW + 8-bit scalar quantizer index over normalized vectors (inner product)."""
from pathlib import Path

import faiss
import numpy as np


def build_index(vectors: np.ndarray, m: int = 32, ef_construction: int = 200) -> faiss.Index:
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexHNSWSQ(vectors.shape[1], faiss.ScalarQuantizer.QT_8bit, m,
                              faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.train(vectors)
    index.add(vectors)
    return index


def set_ef(index: faiss.Index, ef: int) -> None:
    index.hnsw.efSearch = ef


def save_index(index: faiss.Index, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: Path) -> faiss.Index:
    return faiss.read_index(str(path))


def recall_at_k(index: faiss.Index, vectors: np.ndarray, queries: np.ndarray, k: int = 10) -> float:
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    flat = faiss.IndexFlatIP(vectors.shape[1])
    flat.add(vectors)
    _, exact = flat.search(queries, k)
    _, approx = index.search(queries, k)
    hits = [len(set(e) & set(a)) / k for e, a in zip(exact, approx)]
    return float(np.mean(hits))
