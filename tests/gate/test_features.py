import math

import pytest

from src.gate.features import FEATURES, features


def match(dense=0.8, **changes):
    return {"dense_score": dense, "lexical_overlap": 0.4, "number_match": 1.0,
            "name_match": 0.5, "length_ratio": 0.9, **changes}


def test_feature_names_and_order():
    assert FEATURES == ("dense_score", "lexical_overlap", "number_match", "name_match",
                        "length_ratio", "score_gap", "n_close", "query_words")


def test_values_on_hand_made_matches():
    matches = [match(0.8), match(0.75, lexical_overlap=0.1), match(0.7499), match(0.9)]
    values = features("The bus leaves at 9.", matches)
    assert values == pytest.approx([0.8, 0.4, 1.0, 0.5, 0.9, 0.05, 3.0, 5.0])
    assert all(type(v) is float for v in values)


def test_score_gap_is_negative_when_reranking_put_a_lower_dense_score_first():
    values = features("x", [match(0.7), match(0.9)])
    assert values[FEATURES.index("score_gap")] == pytest.approx(-0.2)


def test_one_match():
    values = features("two words", [match(0.6)])
    assert values[FEATURES.index("score_gap")] == pytest.approx(0.6)
    assert values[FEATURES.index("n_close")] == 0.0
    assert values[FEATURES.index("query_words")] == 2.0


def test_no_matches_has_no_features():
    with pytest.raises(ValueError, match="match"):
        features("x", [])


@pytest.mark.parametrize("name", ["dense_score", "lexical_overlap", "number_match",
                                  "name_match", "length_ratio"])
@pytest.mark.parametrize("bad", ["missing", None, math.nan])
def test_bad_signal_names_the_feature(name, bad):
    first = match()
    if bad == "missing":
        del first[name]
    else:
        first[name] = bad
    with pytest.raises(ValueError, match=name):
        features("x", [first])


@pytest.mark.parametrize("bad", [None, math.nan])
def test_bad_dense_score_in_a_later_match(bad):
    with pytest.raises(ValueError, match="dense_score"):
        features("x", [match(), match(0.8), match(bad)])
