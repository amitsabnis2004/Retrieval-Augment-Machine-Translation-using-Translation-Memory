import threading
import time

import pytest
from fastapi.testclient import TestClient

from src.app.contracts import Components, GateDecision
from src.app.gate import ThresholdGate
from src.app.main import create_app, loader_from_env

RESPONSE_FIELDS = {"request_id", "translated_text", "baseline_text", "used_retrieval",
                   "gate_probability", "matches", "latency_ms", "warning"}
MATCH_FIELDS = {"source_text", "target_text", "dense_score", "rank", "accepted"}


def match(rank, score):
    return {"entry_id": f"e{rank}", "source_text": f"source {rank}",
            "target_text": "ಕನ್ನಡ", "dense_score": score, "rank": rank,
            "rerank_score": score}


class Retriever:
    def __init__(self, scores=(0.9, 0.5), error=None):
        self.scores, self.error = scores, error

    def search(self, text, k=5, domain=None):
        if self.error:
            raise self.error
        return [match(i, s) for i, s in enumerate(self.scores, 1)]


class Translator:
    def __init__(self, delay=0.0, takes=None):
        self.calls, self.delay = [], delay
        self.fitting_calls, self.takes = [], takes
        self.active = self.max_active = 0
        self.log = []

    def fitting(self, text, matches):
        self.fitting_calls.append((text, list(matches)))
        self._busy("fitting")
        return list(matches)[:self.takes]

    def _busy(self, name):
        self.log.append((name, threading.get_ident()))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        self.active -= 1

    def translate(self, text, matches=[]):
        self.calls.append((text, list(matches)))
        self._busy("translate")
        return f"ಅನುವಾದ {len(matches)}"


def client(retriever=None, translator=None, log_path=None):
    parts = Components(retriever or Retriever(), ThresholdGate(), translator or Translator())
    return TestClient(create_app(lambda: parts, log_path=log_path))


def post(c, text="Hello", compare=False):
    return c.post("/translate", json={"source_text": text, "compare_baseline": compare})


def test_response_fields():
    with client() as c:
        response = post(c)
    body = response.json()
    assert response.status_code == 200
    assert set(body) == RESPONSE_FIELDS
    assert [set(m) for m in body["matches"]] == [MATCH_FIELDS] * 2
    assert [m["accepted"] for m in body["matches"]] == [True, False]
    assert body["used_retrieval"] is True
    assert body["translated_text"] == "ಅನುವಾದ 1"
    assert body["baseline_text"] is None
    assert body["gate_probability"] is None
    assert body["warning"] is None
    assert body["latency_ms"] >= 0


def test_compare_baseline_translates_twice_when_examples_used():
    translator = Translator()
    with client(translator=translator) as c:
        body = post(c, compare=True).json()
    assert body["translated_text"] == "ಅನುವಾದ 1"
    assert body["baseline_text"] == "ಅನುವಾದ 0"
    assert len(translator.calls) == 2


def test_gate_accepts_nothing():
    translator = Translator()
    with client(Retriever(scores=(0.6, 0.5)), translator) as c:
        body = post(c, compare=True).json()
    assert translator.calls == [("Hello", [])]
    assert body["used_retrieval"] is False
    assert body["baseline_text"] == body["translated_text"]
    assert [m["accepted"] for m in body["matches"]] == [False, False]
    assert body["warning"] is None


def test_no_matches():
    with client(Retriever(scores=())) as c:
        body = post(c).json()
    assert body["matches"] == []
    assert body["used_retrieval"] is False


def test_retrieval_failure_falls_back_to_baseline():
    translator = Translator()
    with client(Retriever(error=RuntimeError("index gone")), translator) as c:
        response = post(c)
    body = response.json()
    assert response.status_code == 200
    assert translator.calls == [("Hello", [])]
    assert body["used_retrieval"] is False
    assert body["matches"] == []
    assert "without examples" in body["warning"]


@pytest.mark.parametrize("text", ["", "   \n\t ", "a" * 1001])
def test_bad_length_is_422(text):
    translator = Translator()
    with client(translator=translator) as c:
        assert post(c, text).status_code == 422
    assert translator.calls == []


def test_length_is_counted_after_stripping():
    translator = Translator()
    with client(translator=translator) as c:
        assert post(c, "  " + "a" * 1000 + "  ").status_code == 200
    assert translator.calls[0][0] == "a" * 1000


def test_input_is_not_split_into_sentences():
    translator = Translator()
    with client(translator=translator) as c:
        post(c, "One. Two.")
    assert [text for text, _ in translator.calls] == ["One. Two."]


def test_health_when_loaded_and_load_runs_once():
    loads = []

    def load():
        loads.append(1)
        return Components(Retriever(), ThresholdGate(), Translator())

    with TestClient(create_app(load, log_path=None)) as c:
        post(c)
        post(c)
        assert c.get("/health").json() == {"status": "ok", "models_loaded": True}
    assert loads == [1]


def test_models_not_loaded():
    def load():
        raise RuntimeError("no weights")

    with TestClient(create_app(load, log_path=None)) as c:
        assert c.get("/health").json() == {"status": "unavailable", "models_loaded": False}
        assert post(c).status_code == 503


def test_translator_calls_never_overlap():
    translator = Translator(delay=0.05)
    codes = []
    with client(translator=translator) as c:
        threads = [threading.Thread(target=lambda: codes.append(post(c).status_code))
                   for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert codes == [200] * 4
    assert translator.max_active == 1
    # fitting and its translate share one lock block: no other request comes between them.
    for first, second in zip(translator.log[::2], translator.log[1::2]):
        assert (first[0], second[0]) == ("fitting", "translate")
        assert first[1] == second[1]


def test_example_that_does_not_fit_is_not_accepted():
    translator = Translator(takes=0)
    with client(translator=translator) as c:
        body = post(c, compare=True).json()
    assert [m["source_text"] for m in translator.fitting_calls[0][1]] == ["source 1"]
    assert translator.calls == [("Hello", [])]
    assert body["used_retrieval"] is False
    assert [m["accepted"] for m in body["matches"]] == [False, False]
    assert body["baseline_text"] == body["translated_text"]


def test_only_the_examples_that_fit_are_accepted():
    translator = Translator(takes=1)
    with client(Retriever(scores=(0.9, 0.8)), translator) as c:
        body = post(c).json()
    assert [m["accepted"] for m in body["matches"]] == [True, False]
    assert body["used_retrieval"] is True
    assert len(translator.calls[0][1]) == 1


def test_gate_probability_is_returned_when_the_example_does_not_fit():
    class Gate:
        def decide(self, text, matches):
            return GateDecision(True, 0.8, matches[:1])

    parts = Components(Retriever(), Gate(), Translator(takes=0))
    with TestClient(create_app(lambda: parts, log_path=None)) as c:
        body = post(c).json()
    assert body["gate_probability"] == 0.8
    assert body["used_retrieval"] is False


def test_unwritable_log_still_translates(tmp_path):
    with client(log_path=tmp_path) as c:  # a directory cannot be opened as a database
        response = post(c)
    assert response.status_code == 200
    assert response.json()["translated_text"] == "ಅನುವಾದ 1"


@pytest.mark.parametrize("origin, allowed", [
    ("http://localhost:3000", True), ("http://127.0.0.1:3000", True),
    ("http://example.com", False), ("http://localhost:3001", False), ("http://192.168.1.5:3000", False)])
def test_cors_allows_only_the_page_on_this_computer(origin, allowed):
    ask = {"Origin": origin, "Access-Control-Request-Method": "POST",
           "Access-Control-Request-Headers": "content-type"}
    with client() as c:
        before = c.options("/translate", headers=ask)  # what a browser asks before it translates
        plain = c.get("/health", headers={"Origin": origin})
    assert before.status_code == (200 if allowed else 400)
    for response in (before, plain):
        assert response.headers.get("access-control-allow-origin") == (origin if allowed else None)


def test_components_from_env(monkeypatch):
    monkeypatch.delenv("RAMT_COMPONENTS", raising=False)
    assert loader_from_env()().translator
    monkeypatch.setenv("RAMT_COMPONENTS", "fake")
    with pytest.raises(ValueError, match="RAMT_COMPONENTS.*stub.*real"):
        loader_from_env()
