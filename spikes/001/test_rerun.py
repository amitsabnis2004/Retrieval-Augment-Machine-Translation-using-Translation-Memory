"""Tests for the pure helpers of the corrected option A rerun."""
from rerun import (
    clean_fields,
    count_leading_quotes,
    overlaps,
    pick_new_heldout,
    pick_training,
    seen_keys,
)


def _row(i, score=0.8, src=None, ref=None, ex_src="e", ex_tgt="ಉ"):
    return {"id": f"sh{i}", "src": src or f"source {i}", "ref": ref or f"ಗುರಿ {i}",
            "ex_src": ex_src, "ex_tgt": ex_tgt, "score": score}


def test_clean_fields_cleans_only_text_and_keeps_input():
    r = _row(1, ref='"ಅ ""ಬ"" ಕ"', ex_tgt='ಉ"')
    out = clean_fields(r)
    assert out["ref"] == '"ಅ "ಬ" ಕ"'
    assert out["ex_tgt"] == "ಉ"
    assert out["id"] == "sh1" and out["score"] == 0.8
    assert r["ex_tgt"] == 'ಉ"'


def test_overlaps_on_english_or_kannada():
    seen = seen_keys([{"src": "Hello, World!", "tgt": "ನಮಸ್ಕಾರ"}])
    assert overlaps(_row(1, src="hello world"), seen)
    assert overlaps(_row(2, ref="ನಮಸ್ಕಾರ."), seen)
    assert not overlaps(_row(3), seen)


def test_pick_new_heldout_excludes_old_low_and_overlapping():
    rows = [_row(i) for i in range(20)] + [_row(20, score=0.5)]
    seen = seen_keys([{"src": "source 3", "tgt": "x"}])
    got = pick_new_heldout(rows, {"sh0", "sh1"}, seen, 0.75, 10, 42)
    ids = [r["id"] for r in got]
    assert len(ids) == 10 and not {"sh0", "sh1", "sh3", "sh20"} & set(ids)
    assert got == pick_new_heldout(rows, {"sh0", "sh1"}, seen, 0.75, 10, 42)


def test_pick_training_filters_and_stops_at_n():
    rows = [
        _row(0, score=0.7),
        _row(1, src='He said "go".', ref="ಅವನು ಹೋಗು ಎಂದ."),
        _row(2, ex_src="a plain one", ex_tgt='"ಉದಾಹರಣೆ ಒಂದು"'),
        _row(3, src="source banned"),
        _row(4),
        _row(5),
        _row(6),
    ]
    seen = seen_keys([{"src": "source banned", "tgt": "x"}])
    got, stats = pick_training(rows, seen, 0.75, 2)
    assert [r["id"] for r in got] == ["sh4", "sh5"]
    assert stats == {"read": 6, "below_score": 1, "quote_mismatch": 2, "overlap": 1}


def test_count_leading_quotes():
    assert count_leading_quotes(['"ಅ', "ಬ", ' "ಕ']) == 1
