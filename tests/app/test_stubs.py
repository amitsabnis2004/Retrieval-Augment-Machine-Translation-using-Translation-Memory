"""The stub triggers that let the web page reach each state, checked through the API."""
import pytest
from fastapi.testclient import TestClient

from src.app.main import create_app
from src.app.stubs import stub_components


def post(text):
    with TestClient(create_app(stub_components, log_path=None)) as c:
        response = c.post("/translate", json={"source_text": text, "compare_baseline": True})
    assert response.status_code == 200
    return response.json()


def test_without_a_trigger_examples_are_used():
    body = post("Good morning")
    assert body["used_retrieval"] is True
    assert [m["accepted"] for m in body["matches"]] == [True, True, False]
    assert body["warning"] is None


@pytest.mark.parametrize("text", ["Please skip this", "SKIP"])
def test_skip_returns_only_matches_below_the_threshold(text):
    body = post(text)
    assert body["used_retrieval"] is False
    assert body["matches"]
    assert all(m["dense_score"] < 0.75 and not m["accepted"] for m in body["matches"])
    assert body["matches"][0]["rank"] == 1
    assert body["warning"] is None


@pytest.mark.parametrize("text", ["nomatch", "A NoMatch sentence"])
def test_nomatch_returns_none(text):
    body = post(text)
    assert body["used_retrieval"] is False
    assert body["matches"] == []
    assert body["warning"] is None


@pytest.mark.parametrize("text", ["fail", "This will FAIL"])
def test_fail_makes_retrieval_raise(text):
    body = post(text)
    assert body["used_retrieval"] is False
    assert body["matches"] == []
    assert body["warning"]


def test_toolong_returns_no_example_that_fits():
    body = post("A TooLong sentence")
    assert body["used_retrieval"] is False
    assert body["matches"]
    assert not any(m["accepted"] for m in body["matches"])
    assert body["baseline_text"] == body["translated_text"]
    assert body["warning"] is None
