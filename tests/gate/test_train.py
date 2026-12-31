import csv
import json

import pytest

from src.evaluation import metrics
from src.gate import labels, train
from src.gate.gate import QualityGate, load_gate
from tests.gate.test_labels import BAD, REF, match, pred, read, write, write_split


@pytest.fixture
def dirs(tmp_path):
    predictions = tmp_path / "predictions"
    write_split(predictions / "run-a" / "gate_train", 200, seed=1)
    write_split(predictions / "run-a" / "gate_dev", 100, seed=2)
    labels.build("run-a", predictions, tmp_path / "gate")
    return {"labels_dir": tmp_path / "gate", "predictions_dir": predictions,
            "runs_dir": tmp_path / "runs"}


def grid_rows(dirs):
    with (dirs["runs_dir"] / "run-a" / "gate" / "grid.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_fixed_settings():
    assert train.THRESHOLDS == tuple(i / 100 for i in range(5, 100, 5))
    assert train.MODELS == ("logistic", "boosting")
    assert labels.MARGINS == (0, 2, 5)
    logistic, boosting = train.new_model("logistic"), train.new_model("boosting")
    assert [type(s).__name__ for _, s in logistic.steps] == ["StandardScaler", "LogisticRegression"]
    assert (logistic.steps[1][1].C, logistic.steps[1][1].max_iter) == (1.0, 1000)
    assert (boosting.n_estimators, boosting.max_depth, boosting.random_state) == (100, 2, 42)


def test_a_separable_set_is_learned(dirs):
    result = train.train("run-a", **dirs)
    gate = load_gate(dirs["runs_dir"] / "run-a" / "gate", "run-a")
    assert isinstance(gate, QualityGate)
    assert gate.decide("x", [match(0.95)]).use_context
    assert not gate.decide("x", [match(0.55)]).use_context
    assert result["uses_example"] == "sometimes"
    assert result["skipped_margins"] == []
    assert set(result["weights"]) == set(train.FEATURES)


def test_grid_is_complete_and_its_scores_are_the_corpus_scores(dirs):
    result = train.train("run-a", **dirs)
    rows = grid_rows(dirs)
    assert len(rows) == 2 * 3 * 19
    best = max(float(r["gate_dev_chrfpp"]) for r in rows)
    assert result["gate_dev_chrfpp"] == best
    meta = json.loads((dirs["runs_dir"] / "run-a" / "gate" / "gate.json").read_text(encoding="utf-8"))
    assert meta["adapter_run"] == "run-a"
    assert (meta["model"], meta["margin"], meta["threshold"], meta["gate_dev_chrfpp"]) == (
        result["model"], result["margin"], result["threshold"], best)
    # The saved gate, applied sentence by sentence, gives the reported score.
    gate = load_gate(dirs["runs_dir"] / "run-a" / "gate", "run-a")
    folder = dirs["predictions_dir"] / "run-a" / "gate_dev"
    outputs = []
    for base, with_ in zip(read(folder / "adapter_none.jsonl"), read(folder / "retrieved.jsonl")):
        use = with_["accepted"] and gate.decide(with_["source_text"], with_["matches"]).use_context
        outputs.append((with_ if use else base)["output"])
    assert metrics.chrfpp(outputs, [REF] * len(outputs)) == best


def row(model="boosting", margin=5, threshold=0.5, score=50.0):
    return {"model": model, "margin": margin, "threshold": threshold, "gate_dev_chrfpp": score}


@pytest.mark.parametrize("winner, loser", [
    (row(score=51.0, threshold=0.05), row("logistic", 0, 0.95, 50.0)),
    (row(threshold=0.6), row("logistic", 0, 0.5)),
    (row("logistic", 5), row("boosting", 0)),
    (row(margin=0), row(margin=2)),
])
def test_tie_rule(winner, loser):
    assert train.select([winner, loser]) == winner
    assert train.select([loser, winner]) == winner


def test_choice_uses_gate_train_and_gate_dev_only(dirs):
    write(dirs["predictions_dir"] / "run-a" / "val", "adapter_none", [{"broken": True}])
    (dirs["labels_dir"] / "run-a" / "val.jsonl").write_text("broken", encoding="utf-8")
    train.train("run-a", **dirs)


def test_unusable_rows_are_not_training_rows(dirs):
    path = dirs["labels_dir"] / "run-a" / "gate_train.jsonl"
    rows = read(path)
    for r in rows:
        if not r["usable"]:
            r["features"] = ["not", "numbers"]
    write(path.parent, "gate_train", rows)
    result = train.train("run-a", **dirs)
    assert result["gate_train_rows"] == sum(r["usable"] for r in rows)


def test_a_margin_with_one_class_is_skipped(dirs):
    path = dirs["labels_dir"] / "run-a" / "gate_train.jsonl"
    rows = read(path)
    for r in rows:
        # Gains of 1 or -1: positive at margin 0 only.
        r["chrf_with"] = r["chrf_without"] + (1 if r["chrf_with"] > r["chrf_without"] else -1)
    write(path.parent, "gate_train", rows)
    result = train.train("run-a", **dirs)
    assert result["skipped_margins"] == [2, 5]
    assert result["margin"] == 0
    assert len(grid_rows(dirs)) == 2 * 19


def test_all_margins_one_class_stops(dirs):
    path = dirs["labels_dir"] / "run-a" / "gate_train.jsonl"
    rows = read(path)
    for r in rows:
        r["chrf_with"] = r["chrf_without"]
    write(path.parent, "gate_train", rows)
    with pytest.raises(ValueError, match="one class"):
        train.train("run-a", **dirs)
    assert not dirs["runs_dir"].exists()


@pytest.mark.parametrize("helps, expected", [(True, "always"), (False, "never")])
def test_says_when_the_gate_always_or_never_uses_the_example(dirs, helps, expected):
    folder = dirs["predictions_dir"] / "run-a" / "gate_dev"
    ids = [f"d{i}" for i in range(20)]
    write(folder, "adapter_none", [pred(i, BAD if helps else REF) for i in ids])
    write(folder, "retrieved",
          [pred(i, REF if helps else BAD, True, [match(0.99 if helps else 0.51)]) for i in ids])
    write(folder, "untuned", [pred(i, BAD) for i in ids])
    labels.build("run-a", dirs["predictions_dir"], dirs["labels_dir"])
    assert train.train("run-a", **dirs)["uses_example"] == expected


@pytest.mark.parametrize("name", ["gate.joblib", "gate.json", "grid.csv"])
def test_existing_gate_files_are_not_overwritten(dirs, name):
    folder = dirs["runs_dir"] / "run-a" / "gate"
    folder.mkdir(parents=True)
    (folder / name).write_bytes(b"old")
    with pytest.raises(FileExistsError):
        train.train("run-a", **dirs)
    assert [p.name for p in folder.iterdir()] == [name]
    assert (folder / name).read_bytes() == b"old"


def test_labels_that_do_not_match_the_predictions_are_refused(dirs):
    write_split(dirs["predictions_dir"] / "run-a" / "gate_dev", 90, seed=2)
    with pytest.raises(ValueError, match="src.gate.labels"):
        train.train("run-a", **dirs)


def test_two_runs_give_the_same_grid(dirs, tmp_path):
    train.train("run-a", **dirs)
    first = grid_rows(dirs)
    other = {**dirs, "runs_dir": tmp_path / "again"}
    train.train("run-a", **other)
    assert grid_rows(other) == first
