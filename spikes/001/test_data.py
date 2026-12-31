import faiss
import numpy as np

import pytest

from data import assert_disjoint, normalize, pick_heldout, retrieve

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


def _rows(scores):
    return [{"id": f"sh{i}", "src": f"s{i}", "ref": f"r{i}", "score": s} for i, s in enumerate(scores)]


def test_pick_heldout_filters_and_is_seeded():
    rows = _rows([0.5, 0.6, 0.74] + [0.75 + i * 0.001 for i in range(30)])
    a = pick_heldout(rows, 0.75, 10, 42)
    b = pick_heldout(rows, 0.75, 10, 42)
    assert len(a) == 10
    assert all(r["score"] >= 0.75 for r in a)
    assert [r["id"] for r in a] == [r["id"] for r in b]


def test_pick_heldout_returns_all_when_few_qualify():
    rows = _rows([0.5, 0.8, 0.9, 0.2])
    got = pick_heldout(rows, 0.75, 10, 42)
    assert sorted(r["id"] for r in got) == ["sh1", "sh2"]


def test_assert_disjoint():
    held = [{"id": "sh0", "src": "Hello, World!", "ref": "ref A"}]
    with pytest.raises(ValueError):
        assert_disjoint(held, [{"src": "hello world", "tgt": "x"}])
    with pytest.raises(ValueError):
        assert_disjoint(held, [{"src": "other", "tgt": "REF a!"}])
    assert_disjoint(held, [{"src": "other", "tgt": "different"}, {"src": "z", "ref": "w"}])
