import faiss
import numpy as np

from data import normalize, retrieve

POOL = [
    {"src": "The farmer grows rice.", "tgt": "A"},      # identical English to query
    {"src": "A different sentence", "tgt": "REF one"},  # identical Kannada to reference
    {"src": "Farmers grow crops", "tgt": "B"},          # valid
    {"src": "Totally unrelated", "tgt": "C"},
]
VECS = np.array([[1, 0], [0.95, 0.31], [0.8, 0.6], [0, 1]], dtype="float32")
VECS /= np.linalg.norm(VECS, axis=1, keepdims=True)


def test_normalize():
    assert normalize("  Hello,   WORLD! ") == "hello world"


def test_retrieve_skips_identical_english_and_kannada():
    index = faiss.IndexFlatIP(2)
    index.add(VECS)
    q = np.array([[1, 0]], dtype="float32")
    res = retrieve(q, ["the farmer grows rice"], ["ref  one!"], index, POOL, k=4)
    assert res[0][0] == 2


def test_retrieve_none_when_nothing_valid():
    index = faiss.IndexFlatIP(2)
    index.add(VECS[:2])
    q = np.array([[1, 0]], dtype="float32")
    assert retrieve(q, ["The farmer grows rice"], ["REF one"], index, POOL[:2], k=2) == [None]
