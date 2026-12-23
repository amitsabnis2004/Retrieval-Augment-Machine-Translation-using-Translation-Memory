import json
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from src.evaluation import metrics
from src.evaluation.__main__ import main
from src.evaluation.compare import compare_files, paired_bootstrap
from src.evaluation.score import load_predictions

FIXTURES = Path(__file__).parents[1] / "fixtures" / "eval"
A, B = FIXTURES / "system_a.jsonl", FIXTURES / "system_b.jsonl"


def columns():
    a, b = load_predictions(A), load_predictions(B)
    return [r["output"] for r in a], [r["output"] for r in b], [r["reference"] for r in a]


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def test_identical_systems():
    a, _, refs = columns()
    result = paired_bootstrap(a, a, refs, n=50)
    assert result == {"difference": 0, "low": 0, "high": 0, "significant": False}


@pytest.mark.parametrize("metric", ["chrfpp", "bleu"])
def test_better_system_has_interval_above_zero_and_is_reproducible(metric):
    a, b, refs = columns()
    first = paired_bootstrap(a, b, refs, metric=metric)
    assert first["low"] > 0 and first["significant"]
    assert paired_bootstrap(a, b, refs, metric=metric) == first
    worse = paired_bootstrap(b, a, refs, metric=metric)
    assert worse["high"] < 0 and worse["significant"]


@pytest.mark.parametrize("metric", ["chrfpp", "bleu"])
def test_fast_bootstrap_equals_direct_rescoring(metric):
    a, b, refs = columns()
    score = getattr(metrics, metric)
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(200):
        idx = rng.integers(0, len(refs), len(refs))
        r = [refs[i] for i in idx]
        diffs.append(score([a[i] for i in idx], r) - score([b[i] for i in idx], r))
    low, high = np.percentile(diffs, [2.5, 97.5])
    result = paired_bootstrap(a, b, refs, metric=metric, n=200)
    assert result["difference"] == pytest.approx(score(a, refs) - score(b, refs), abs=1e-6)
    assert result["low"] == pytest.approx(low, abs=1e-6)
    assert result["high"] == pytest.approx(high, abs=1e-6)


def test_bootstrap_rejects_unequal_lengths():
    with pytest.raises(ValueError, match="length"):
        paired_bootstrap(["a"], ["a", "b"], ["a"])


def test_compare_fixture():
    result = compare_files(A, B)
    assert [result[g]["n"] for g in ("all", "matched", "unmatched")] == [12, 6, 6]
    assert result["match_share"] == 0.5
    for group in ("all", "matched", "unmatched"):
        assert result[group]["chrfpp"]["difference"] > 0
        assert set(result[group]["bleu"]) == {"difference", "low", "high", "significant"}
    shares = result["sentence_shares"]
    assert sum(shares.values()) == pytest.approx(1)
    assert shares["a_better"] > 0.9


def test_min_score_narrows_the_matched_group(tmp_path):
    rows = load_predictions(A)
    used = [r for r in rows if r["accepted"]]
    for i, r in enumerate(used):
        r["matches"] = [{"dense_score": 0.75 if i < 2 else 0.74}]
    result = compare_files(write(tmp_path / "a.jsonl", rows), B, min_score=0.75)
    assert (result["matched"]["n"], result["unmatched"]["n"]) == (2, len(rows) - 2)


def test_compare_pairs_by_id_not_by_line(tmp_path):
    shuffled = write(tmp_path / "b.jsonl", load_predictions(B)[::-1])
    result = compare_files(A, shuffled)
    expected = compare_files(A, B)
    for key in ("all", "matched", "unmatched", "sentence_shares"):
        assert result[key] == expected[key]


def test_compare_accepts_nfd_reference(tmp_path):
    rows = load_predictions(B)
    for r in rows:
        r["reference"] = unicodedata.normalize("NFD", r["reference"])
    assert compare_files(A, write(tmp_path / "b.jsonl", rows))["all"] == compare_files(A, B)["all"]


def test_compare_group_with_no_sentences_is_null():
    result = compare_files(B, A)  # system B never uses an example
    assert result["matched"] == {"n": 0, "chrfpp": None, "bleu": None}
    assert result["unmatched"]["n"] == 12


@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("change", ["missing", "repeated"])
def test_compare_names_a_missing_or_repeated_id(tmp_path, side, change):
    rows = load_predictions(A if side == "a" else B)
    rows = rows[:4] + rows[5:] if change == "missing" else rows + [rows[4]]
    bad = write(tmp_path / "bad.jsonl", rows)
    with pytest.raises(ValueError, match="s05"):
        compare_files(bad, B) if side == "a" else compare_files(A, bad)


def test_compare_stops_on_different_reference(tmp_path):
    rows = load_predictions(B)
    rows[2]["reference"] += " x"
    with pytest.raises(ValueError, match="s03"):
        compare_files(A, write(tmp_path / "b.jsonl", rows))


def test_cli_score_and_compare(tmp_path, capsys):
    main(["score", str(A), "--name", "a", "--out", str(tmp_path / "runs")])
    assert json.loads(capsys.readouterr().out)["all"]["n"] == 12
    target = tmp_path / "cmp.json"
    main(["compare", str(A), str(B), "--out", str(target)])
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(target.read_text(encoding="utf-8"))
    with pytest.raises(SystemExit) as stopped:
        main(["compare", str(A), str(B), "--out", str(target)])
    assert stopped.value.code == 1
    assert "already exists" in capsys.readouterr().err
