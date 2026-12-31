from src.app.gate import ThresholdGate
from src.app.stubs import stub_components


def match(entry_id, score):
    return {"entry_id": entry_id, "dense_score": score}


def test_threshold_boundary():
    decision = ThresholdGate().decide("x", [match("a", 0.75), match("b", 0.7499)])
    assert decision.use_context is True
    assert decision.probability is None
    assert [m["entry_id"] for m in decision.selected] == ["a"]


def test_at_most_three_in_given_order():
    matches = [match("a", 0.8), match("b", 0.99), match("c", 0.76), match("d", 0.9)]
    decision = ThresholdGate().decide("x", matches)
    assert [m["entry_id"] for m in decision.selected] == ["a", "b", "c"]


def test_no_candidates():
    decision = ThresholdGate().decide("x", [])
    assert decision.use_context is False
    assert decision.probability is None
    assert decision.selected == []


def test_stub_translator_marks_output_and_differs_with_examples():
    parts = stub_components()
    plain = parts.translator.translate("Hello")
    with_examples = parts.translator.translate("Hello", parts.retriever.search("Hello"))
    assert plain != with_examples
    for output in (plain, with_examples):
        assert "ಸ್ಟಬ್" in output
