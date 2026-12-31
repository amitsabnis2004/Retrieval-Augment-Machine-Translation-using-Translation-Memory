import numpy as np

from src.tm_indexer.index import build_index, recall_at_k, set_ef


def test_recall_on_random_vectors():
    rng = np.random.default_rng(42)
    v = rng.standard_normal((2000, 64)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    q = rng.standard_normal((200, 64)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    index = build_index(v)
    set_ef(index, 128)
    r = recall_at_k(index, v, q, k=10)
    print(f"recall@10 = {r:.4f}")
    assert r >= 0.95
