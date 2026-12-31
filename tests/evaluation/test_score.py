import json
from pathlib import Path

import pytest

from src.evaluation.score import load_predictions, score_file

FIXTURE = Path(__file__).parents[1] / "fixtures" / "eval" / "system_a.jsonl"


def row(id="s1", output="one two three four", accepted=True, **extra):
    return {"id": id, "source_text": "x", "reference": "one two three four",
            "output": output, "matches": [], "accepted": accepted, **extra}


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def test_fixture_summary_and_sentence_file(tmp_path):
    summary = score_file(FIXTURE, "a", out=tmp_path, config={"k": 1})
    (run,) = tmp_path.iterdir()
    assert run.name.endswith("-a")
    assert json.loads((run / "summary.json").read_text(encoding="utf-8")) == summary
    assert [summary[g]["n"] for g in ("all", "matched", "unmatched")] == [12, 6, 6]
    assert summary["match_share"] == 0.5
    assert summary["empty_outputs"] == 0
    for group in ("all", "matched", "unmatched"):
        for metric in ("chrfpp", "bleu", "meteor"):
            assert 0 < summary[group][metric] <= 100
        assert summary[group]["bertscore"] is None
    assert summary["bertscore_model"] is None
    assert "tok:13a" in summary["bleu_signature"]
    assert "exact" in summary["meteor_note"]
    assert summary["config"] == {"k": 1}
    assert len(summary["input_sha256"]) == 64
    assert summary["run_id"] and summary["code_commit"]
    assert isinstance(summary["code_dirty"], bool)
    assert {"sacrebleu", "nltk", "numpy", "bert-score", "python"} <= set(summary["versions"])
    lines = (run / "sentences.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert len(lines) == 12
    assert first["chrfpp"] == pytest.approx(100)
    assert {k: v for k, v in first.items() if k != "chrfpp"} == load_predictions(FIXTURE)[0]


def test_injected_bertscore_is_used_per_group(tmp_path):
    calls = []

    def fake(outputs, references):
        calls.append(len(outputs))
        return 42.0

    summary = score_file(FIXTURE, "a", out=tmp_path, bertscore_fn=fake)
    assert calls == [12, 6, 6]
    assert summary["matched"]["bertscore"] == 42.0
    assert summary["bertscore_model"] == "bert-base-multilingual-cased"


@pytest.mark.parametrize("accepted, empty_group", [(True, "unmatched"), (False, "matched")])
def test_a_group_with_no_sentences_is_null(tmp_path, accepted, empty_group):
    path = write(tmp_path / "p.jsonl", [row(accepted=accepted)])
    summary = score_file(path, "a", out=tmp_path / "out", bertscore_fn=lambda o, r: 1.0)
    assert summary[empty_group] == {"n": 0, "chrfpp": None, "bleu": None, "meteor": None, "bertscore": None}


def test_empty_output_is_counted(tmp_path):
    path = write(tmp_path / "p.jsonl", [row(), row("s2", output="  ")])
    summary = score_file(path, "a", out=tmp_path / "out")
    assert summary["empty_outputs"] == 1
    assert summary["all"]["n"] == 2
    assert summary["all"]["chrfpp"] < 100


def test_existing_results_folder_is_not_overwritten(tmp_path):
    score_file(FIXTURE, "a", out=tmp_path)
    (run,) = tmp_path.iterdir()
    before = (run / "summary.json").read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        score_file(FIXTURE, "a", out=tmp_path)
    assert (run / "summary.json").read_bytes() == before


@pytest.mark.parametrize("rows, message", [
    ([row("dup7"), row("dup7")], "dup7"),
    ([{k: v for k, v in row().items() if k != "id"}], "id"),
    ([row(id="")], "id"),
    ([{k: v for k, v in row("s9").items() if k != "output"}], "output"),
    ([row(accepted="true")], "accepted"),
    ([row(matches=None) | {"matches": "none"}], "matches"),
    ([], "no rows"),
])
def test_bad_files_stop_the_run(tmp_path, rows, message):
    path = write(tmp_path / "p.jsonl", rows)
    with pytest.raises(ValueError, match=message):
        score_file(path, "a", out=tmp_path / "out")
    assert not (tmp_path / "out").exists()
