import sqlite3
from contextlib import closing

from fastapi.testclient import TestClient

from src.app.main import create_app
from src.app.stubs import stub_components
from src.app.contracts import Components
from src.app.gate import ThresholdGate


def rows(path, table):
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(f"SELECT * FROM {table}")]


def send(path, gate, compare=False):
    stubs = stub_components()
    parts = Components(stubs.retriever, gate, stubs.translator)
    with TestClient(create_app(lambda: parts, log_path=path)) as c:
        return c.post("/translate",
                      json={"source_text": "Hello", "compare_baseline": compare}).json()


def test_used_request(tmp_path):
    path = tmp_path / "new" / "requests.db"
    body = send(path, ThresholdGate())
    [request] = rows(path, "translation_request")
    assert set(request) == {"request_id", "source_text", "source_lang", "target_lang",
                            "created_at", "baseline_output", "ramt_output", "retrieval_used"}
    assert request["request_id"] == body["request_id"]
    assert request["source_text"] == "Hello"
    assert (request["source_lang"], request["target_lang"]) == ("eng_Latn", "kan_Knda")
    assert request["created_at"]
    assert request["ramt_output"] == body["translated_text"]
    assert request["baseline_output"] is None
    assert request["retrieval_used"] == 1

    matches = rows(path, "retrieval_match")
    assert set(matches[0]) == {"request_id", "tm_entry_id", "rank_no",
                               "similarity_score", "accepted"}
    assert {m["request_id"] for m in matches} == {body["request_id"]}
    assert [m["rank_no"] for m in matches] == [m["rank"] for m in body["matches"]]
    assert [m["similarity_score"] for m in matches] == [m["dense_score"] for m in body["matches"]]
    assert [m["accepted"] for m in matches] == [int(m["accepted"]) for m in body["matches"]]
    assert [m["tm_entry_id"] for m in matches] == [
        m["entry_id"] for m in stub_components().retriever.search("Hello")]


def test_skipped_request(tmp_path):
    path = tmp_path / "requests.db"
    body = send(path, ThresholdGate(threshold=1.01))
    [request] = rows(path, "translation_request")
    assert request["ramt_output"] is None
    assert request["baseline_output"] == body["translated_text"]
    assert request["retrieval_used"] == 0
    assert {m["accepted"] for m in rows(path, "retrieval_match")} == {0}


def test_used_request_with_baseline(tmp_path):
    path = tmp_path / "requests.db"
    body = send(path, ThresholdGate(), compare=True)
    [request] = rows(path, "translation_request")
    assert request["baseline_output"] == body["baseline_text"]
    assert request["ramt_output"] == body["translated_text"]
