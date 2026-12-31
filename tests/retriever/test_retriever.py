import logging
import threading
import time

import numpy as np
import pytest

from src.data.text import pair_id
from src.embeddings.labse import EmbeddingService
from src.retriever import retriever as retriever_mod
from src.retriever.retriever import SemanticRetriever
from src.tm_indexer.index import build_index, save_index
from src.tm_indexer.store import TranslationMemoryRepository

FIELDS = {"entry_id", "source_text", "target_text", "domain", "dense_score", "lexical_overlap",
          "number_match", "name_match", "same_domain", "length_ratio", "rerank_score", "rank"}
QUERY = "The farmers received 500 rupees."


def unit(cos: float, axis: int) -> np.ndarray:
    """Unit vector with the given cosine to the query vector (axis 0)."""
    v = np.zeros(16, dtype=np.float32)
    v[0] = cos
    v[axis] = np.sqrt(max(0.0, 1.0 - cos * cos))
    return v


class TableEncoder:
    """Returns the query vector for any text; raises on concurrent use, like a fast tokenizer."""

    def __init__(self):
        self.calls = 0
        self.busy = False

    def encode(self, texts):
        if self.busy:
            raise RuntimeError("Already borrowed")
        self.busy = True
        try:
            time.sleep(0.001)
            self.calls += 1
            return np.stack([unit(1.0, 1) for _ in texts])
        finally:
            self.busy = False


class FakeIndex:
    """Fixed scores and ids, padded with -1 as FAISS does."""

    def __init__(self, scores, ids):
        self.scores, self.ids = scores, ids

    def search(self, queries, k):
        scores = (list(self.scores) + [-3.4e38] * k)[:k]
        ids = (list(self.ids) + [-1] * k)[:k]
        return np.array([scores], dtype=np.float32), np.array([ids], dtype=np.int64)


def make_repo(tmp_path, pairs, domains=None):
    repo = TranslationMemoryRepository(tmp_path / "tm.db")
    repo.create()
    repo.add([{"id": pair_id(f"{i} {en}"), "source_text": en, "target_text": kn,
               "domain": domains[i] if domains else "general"}
              for i, (en, kn) in enumerate(pairs)])
    return repo


def make(tmp_path, pairs, scores, ids=None, domains=None, encoder=None, **kw):
    repo = make_repo(tmp_path, pairs, domains)
    index = FakeIndex(scores, ids if ids is not None else list(range(len(pairs))))
    return SemanticRetriever(encoder or TableEncoder(), repo, index, **kw)


PAIRS = [("The weather is pleasant today.", "ಅನುವಾದ ೧"),
         ("The farmers received 500 rupees.", "ಅನುವಾದ ೨"),
         ("The farmers received some money.", "ಅನುವಾದ ೩")]


def test_exact_fields_ordered_by_rerank_score(tmp_path):
    got = make(tmp_path, PAIRS, [0.9, 0.8, 0.7]).search(QUERY)
    assert all(set(r) == FIELDS for r in got)
    assert [r["source_text"] for r in got] == [PAIRS[1][0], PAIRS[2][0], PAIRS[0][0]]
    assert [r["rank"] for r in got] == [1, 2, 3]
    assert [r["rerank_score"] for r in got] == sorted((r["rerank_score"] for r in got), reverse=True)
    top = got[0]
    assert top["target_text"] == "ಅನುವಾದ ೨" and top["domain"] == "general"
    assert top["dense_score"] == pytest.approx(0.8)
    assert top["same_domain"] is False
    assert top["rerank_score"] == pytest.approx((0.8 + 1 + 1 + 1 + 1) / 5)


def test_k_limits_results(tmp_path):
    got = make(tmp_path, PAIRS, [0.9, 0.8, 0.7]).search(QUERY, k=2)
    assert [r["rank"] for r in got] == [1, 2]


def test_wrong_number_ranks_below_right_number(tmp_path):
    pairs = [("The farmers received 900 rupees.", "ಎ"), ("The farmers received 500 rupees.", "ಬಿ")]
    got = make(tmp_path, pairs, [0.9, 0.9]).search(QUERY)
    assert [r["number_match"] for r in got] == [1.0, 0.0]
    assert got[0]["target_text"] == "ಬಿ"


def test_ties_break_by_dense_score_then_entry_id(tmp_path):
    pairs = [("alpha one", "ಎ"), ("alpha two", "ಬಿ"), ("alpha six", "ಸಿ")]
    r = make(tmp_path, pairs, [0.6, 0.9, 0.9], weights={"length_ratio": 1.0})
    got = r.search("alpha ten")
    tied = sorted(pair_id(f"{i} {pairs[i][0]}") for i in (1, 2))
    assert [g["entry_id"] for g in got] == tied + [pair_id(f"0 {pairs[0][0]}")]


@pytest.mark.parametrize("text", ["", "   \n\t"])
def test_empty_input(tmp_path, text):
    enc = TableEncoder()
    assert make(tmp_path, PAIRS, [0.9, 0.8, 0.7], encoder=enc).search(text) == []
    assert enc.calls == 0


def test_nothing_above_floor(tmp_path):
    assert make(tmp_path, PAIRS, [0.49, 0.3, 0.1]).search(QUERY) == []


def test_floor_is_inclusive_and_configurable(tmp_path):
    r = make(tmp_path, PAIRS, [0.5, 0.3, 0.1])
    assert len(r.search(QUERY)) == 1
    r.floor = 0.2
    assert len(r.search(QUERY)) == 2


def test_missing_vector_id_is_skipped_and_scores_stay_with_their_rows(tmp_path):
    got = make(tmp_path, PAIRS, [0.95, 0.9, 0.8], ids=[77, 2, 0]).search(QUERY)
    assert {r["source_text"]: round(r["dense_score"], 3) for r in got} == {
        PAIRS[2][0]: 0.9, PAIRS[0][0]: 0.8}


def test_score_above_one_is_clipped(tmp_path):
    got = make(tmp_path, PAIRS[1:2], [1.0004]).search(QUERY)
    assert got[0]["dense_score"] == 1.0 and got[0]["rerank_score"] <= 1.0


def test_equal_pairs_returned_once(tmp_path):
    pairs = [("The farmers met.", "ರೈತರು ಭೇಟಿಯಾದರು."), ("the farmers met", "ರೈತರು ಭೇಟಿಯಾದರು"),
             ("The farmers met.", "ರೈತರು ಸೇರಿದರು.")]
    got = make(tmp_path, pairs, [0.8, 0.9, 0.7]).search("The farmers met.")
    assert len(got) == 2 and got[0]["source_text"] == "the farmers met"
    assert [r["rank"] for r in got] == [1, 2]


def test_same_domain(tmp_path):
    r = make(tmp_path, PAIRS[:2], [0.9, 0.8], domains=["health", "general"])
    assert {g["domain"]: g["same_domain"] for g in r.search(QUERY, domain="health")} == {
        "health": True, "general": False}
    assert not any(g["same_domain"] for g in r.search(QUERY))


def test_real_index_smaller_than_pool(tmp_path):
    enc = TableEncoder()
    repo = make_repo(tmp_path, PAIRS)
    index = build_index(np.stack([unit(c, i + 1) for i, c in enumerate([0.9, 1.0, 0.7])]))
    got = SemanticRetriever(enc, repo, index).search(QUERY, k=10)
    assert len(got) == 3
    assert got[0]["dense_score"] == pytest.approx(1.0, abs=0.02)
    assert all(0.0 <= r["dense_score"] <= 1.0 for r in got)


class LongEncoder(TableEncoder):
    def is_too_long(self, text):
        return len(text.split()) > 3


def test_too_long_warns(tmp_path, caplog):
    r = make(tmp_path, PAIRS, [0.9, 0.8, 0.7], encoder=LongEncoder())
    with caplog.at_level(logging.WARNING):
        assert r.search(QUERY)
    assert "truncated" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        r.search("short one")
    assert caplog.text == ""


class FakeModel:
    max_seq_length = 6

    @staticmethod
    def tokenizer(text):
        return {"input_ids": [0] + text.split() + [1]}  # special tokens count against the limit


def test_is_too_long_uses_model_tokenizer_and_limit():
    service = EmbeddingService.__new__(EmbeddingService)  # no model load
    service.model = FakeModel()
    assert service.is_too_long("a b c d") is False
    assert service.is_too_long("a b c d e") is True


def test_two_threads_search_at_once(tmp_path):
    r = make(tmp_path, PAIRS, [0.9, 0.8, 0.7])
    expected = r.search(QUERY)
    results, errors = [], []

    def run():
        try:
            for _ in range(20):
                results.append(r.search(QUERY))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(results) == 40 and all(x == expected for x in results)


def save_tm(tmp_path, rows: int, vectors: int):
    make_repo(tmp_path, PAIRS[:rows])
    save_index(build_index(np.stack([unit(1.0 - i * 0.1, i + 1) for i in range(vectors)])),
               tmp_path / "tm.index")


def test_load_opens_db_and_index(tmp_path, monkeypatch):
    save_tm(tmp_path, 3, 3)
    made = {}

    def fake_service(device):
        made["device"] = device
        return TableEncoder()

    monkeypatch.setattr(retriever_mod, "EmbeddingService", fake_service)
    assert len(SemanticRetriever.load(tmp_path).search(QUERY)) == 3
    assert made["device"] == "cpu"


@pytest.mark.parametrize("missing", ["tm.db", "tm.index"])
def test_load_missing_file(tmp_path, missing):
    save_tm(tmp_path, 2, 2)
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        SemanticRetriever.load(tmp_path)
    assert not (tmp_path / missing).exists()


def test_load_count_mismatch(tmp_path):
    save_tm(tmp_path, 3, 2)
    with pytest.raises(RuntimeError, match="3 rows.*2 vectors"):
        SemanticRetriever.load(tmp_path)
