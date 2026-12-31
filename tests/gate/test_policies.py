import json

import pytest
from IndicTransToolkit import IndicProcessor

from src.evaluation import metrics
from src.evaluation.__main__ import main as evaluation
from src.evaluation.score import load_predictions
from src.gate import labels, policies, train
from src.gate.gate import load_gate
from src.models.predict import predict
from src.models.translation import TranslationService
from tests.gate.test_labels import BAD, REF, match, pred, write, write_split
from tests.models.test_translation import FakeModel, FakeTokenizer

NAMES = ("never", "always", "dense", "rules", "learned", "perfect")


@pytest.fixture
def dirs(tmp_path):
    predictions = tmp_path / "predictions"
    write_split(predictions / "run-a" / "gate_train", 200, seed=1)
    write_split(predictions / "run-a" / "gate_dev", 100, seed=2, cut=0.8)
    write_split(predictions / "run-a" / "val", 100, seed=3, cut=0.6, noise=0.1)
    labels.build("run-a", predictions, tmp_path / "gate")
    train.train("run-a", tmp_path / "gate", predictions, tmp_path / "runs")
    return {"predictions_dir": predictions, "runs_dir": tmp_path / "runs"}


def files(dirs, split="val"):
    folder = dirs["predictions_dir"] / "run-a" / split
    return {n: load_predictions(folder / f"policy_{n}.jsonl") for n in NAMES}


def source(dirs, split="val"):
    folder = dirs["predictions_dir"] / "run-a" / split
    return (load_predictions(folder / "adapter_none.jsonl"),
            load_predictions(folder / "retrieved.jsonl"))


def test_fixed_settings():
    assert policies.DENSE_THRESHOLDS == tuple(i / 100 for i in range(50, 96))


def test_each_policy_picks_the_right_output(dirs):
    result = policies.build("run-a", "val", **dirs)
    adapter_none, retrieved = source(dirs)
    gate = load_gate(dirs["runs_dir"] / "run-a" / "gate", "run-a")
    threshold = result["dense_threshold"]

    def expected(name, base, with_):
        first = (with_["matches"] or [None])[0]
        return with_["accepted"] and {
            "never": lambda: False,
            "always": lambda: True,
            "dense": lambda: first["dense_score"] >= threshold,
            "rules": lambda: (first["dense_score"] >= 0.75 and first["number_match"] == 1
                              and first["name_match"] == 1),
            "learned": lambda: gate.decide(with_["source_text"], with_["matches"]).use_context,
            "perfect": lambda: (metrics.sentence_chrfpp(with_["output"], REF)
                                > metrics.sentence_chrfpp(base["output"], REF)),
        }[name]()

    out = files(dirs)
    for name, rows in out.items():
        for base, with_, got in zip(adapter_none, retrieved, rows, strict=True):
            use = expected(name, base, with_)
            assert got["accepted"] is use, (name, got["id"])
            assert got["output"] == (with_ if use else base)["output"]
            assert (got["id"], got["reference"], got["matches"]) == (
                with_["id"], with_["reference"], with_["matches"])
        summary = result["policies"][name]
        assert summary["chrfpp"] == metrics.chrfpp([r["output"] for r in rows], [REF] * len(rows))
        assert summary["example_share"] == sum(r["accepted"] for r in rows) / len(rows)

    def mean(rows):
        return sum(metrics.sentence_chrfpp(r["output"], r["reference"]) for r in rows) / len(rows)

    assert all(mean(out["perfect"]) >= mean(rows) for rows in out.values())
    assert result["policies"]["never"]["worse_than_fallback_share"] == 0
    assert result["policies"]["perfect"]["worse_than_fallback_share"] == 0
    assert result["policies"]["always"]["worse_than_fallback_share"] > 0


def test_rules_need_numbers_and_names(tmp_path, dirs):
    folder = dirs["predictions_dir"] / "run-a" / "val"
    matches = [match(0.9), match(0.9, number=0.5), match(0.9, name=0.0), match(0.74), match(0.75)]
    ids = [f"r{i}" for i in range(len(matches))]
    write(folder, "adapter_none", [pred(i, BAD) for i in ids])
    write(folder, "retrieved", [pred(i, REF, True, [m]) for i, m in zip(ids, matches)])
    policies.build("run-a", "val", **dirs)
    assert [r["accepted"] for r in files(dirs)["rules"]] == [True, False, False, False, True]


def test_perfect_takes_the_example_only_when_strictly_better(dirs):
    folder = dirs["predictions_dir"] / "run-a" / "val"
    write(folder, "adapter_none", [pred("a", REF), pred("b", BAD)])
    write(folder, "retrieved",
          [pred("a", REF, True, [match(0.9)]), pred("b", REF, True, [match(0.9)])])
    policies.build("run-a", "val", **dirs)
    assert [r["accepted"] for r in files(dirs)["perfect"]] == [False, True]


def test_dense_threshold_is_chosen_on_gate_dev(dirs, tmp_path):
    first = policies.build("run-a", "val", **dirs)["dense_threshold"]
    # gate_dev is separable at 0.8, val at 0.6.
    assert 0.77 <= first <= 0.85
    folder = dirs["predictions_dir"] / "run-a" / "val"
    for path in folder.glob("polic*"):
        path.unlink()
    write_split(folder, 100, seed=4, cut=0.55)
    assert policies.build("run-a", "val", **dirs)["dense_threshold"] == first


def test_dense_tie_takes_the_higher_threshold(dirs):
    folder = dirs["predictions_dir"] / "run-a" / "gate_dev"
    write(folder, "adapter_none", [pred("a", BAD)])
    write(folder, "retrieved", [pred("a", REF, True, [match(0.9)])])
    assert policies.build("run-a", "val", **dirs)["dense_threshold"] == 0.9


@pytest.mark.parametrize("split", ["test", "gate_dev", "gate_train"])
def test_only_val_is_scored(dirs, split):
    with pytest.raises(ValueError, match=split):
        policies.build("run-a", split, **dirs)


def test_existing_files_are_not_overwritten(dirs):
    folder = dirs["predictions_dir"] / "run-a" / "val"
    (folder / "policy_learned.jsonl").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        policies.build("run-a", "val", **dirs)
    assert [p.name for p in folder.glob("policy*")] == ["policy_learned.jsonl"]
    assert (folder / "policy_learned.jsonl").read_bytes() == b"old"


def test_a_missing_gate_is_an_error_not_a_threshold(dirs):
    (dirs["runs_dir"] / "run-a" / "gate" / "gate.joblib").unlink()
    with pytest.raises(FileNotFoundError, match="src.gate.train"):
        policies.build("run-a", "val", **dirs)


def test_command_line_then_score_and_compare(dirs, tmp_path, capsys):
    policies.main(["--run", "run-a", "--split", "val", "--predictions",
                   str(dirs["predictions_dir"]), "--runs", str(dirs["runs_dir"])])
    printed = json.loads(capsys.readouterr().out)
    folder = dirs["predictions_dir"] / "run-a" / "val"
    assert json.loads((folder / "policies.json").read_text(encoding="utf-8")) == printed
    learned = folder / "policy_learned.jsonl"
    evaluation(["score", str(learned), "--name", "learned", "--out", str(tmp_path / "results")])
    evaluation(["compare", str(learned), str(folder / "policy_never.jsonl"),
                "--out", str(tmp_path / "cmp.json")])
    comparison = json.loads((tmp_path / "cmp.json").read_text(encoding="utf-8"))
    assert comparison["all"]["chrfpp"]["difference"] > 0


class HelpfulModel(FakeModel):
    """The example helps "good" sentences and hurts "bad" ones."""

    def generate(self, input_ids, **kwargs):
        return [(self.on, s) for s in input_ids]


class HelpfulTokenizer(FakeTokenizer):
    def batch_decode(self, out, **kwargs):
        # The example helps the "good" sentences and hurts the others.
        return [REF if ("### " in s) == ("good" in s.split("### ")[-1]) else BAD for _, s in out]


def test_end_to_end_from_examples_to_comparison(tmp_path):
    words = "alpha beta gamma delta river house green stone cloud table".split()
    for seed, split in enumerate(("gate_train", "gate_dev", "val")):
        rows = []
        for i in range(60):
            good = (i + seed) % 2 == 0
            memory = {**match((0.8 if good else 0.55) + (i % 7) / 100),
                      "source_text": f"memory {words[i % 10]} {words[i // 10]}"}
            rows.append({"id": f"{split}-{i:02d}", "target_text": REF, "domain": "general",
                         "source_text": f"{'good' if good else 'bad'} {words[i % 10]} {words[i // 10]}",
                         "matches": [] if i % 11 == 10 else [memory]})
        write(tmp_path / "examples", split, rows)
    adapter = tmp_path / "runs" / "run-a" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "weights").write_bytes(b"x")
    service = TranslationService(HelpfulModel(), HelpfulTokenizer(),
                                 IndicProcessor(inference=True), IndicProcessor(inference=False))
    predictions = tmp_path / "predictions"
    for split in ("gate_train", "gate_dev", "val"):
        systems = ["adapter_none", "retrieved"]
        systems += {"gate_train": [], "gate_dev": ["untuned"],
                    "val": ["untuned", "random"]}[split]
        for system in systems:
            predict("run-a", split, system, tmp_path / "examples", predictions, tmp_path / "runs",
                    service=service)

    report = labels.build("run-a", predictions, tmp_path / "gate")
    assert not report["stop"]["stop"]
    train.train("run-a", tmp_path / "gate", predictions, tmp_path / "runs")
    result = policies.build("run-a", "val", predictions, tmp_path / "runs")
    scores = {n: p["chrfpp"] for n, p in result["policies"].items()}
    assert scores["learned"] == scores["perfect"] > max(scores["always"], scores["never"])

    folder = predictions / "run-a" / "val"
    for name in ("adapter_none", "untuned", "retrieved", "random", "policy_learned"):
        evaluation(["score", str(folder / f"{name}.jsonl"), "--name", name,
                    "--out", str(tmp_path / "results")])
    for other in ("random", "adapter_none", "untuned"):
        evaluation(["compare", str(folder / "retrieved.jsonl"), str(folder / f"{other}.jsonl"),
                    "--out", str(tmp_path / f"{other}.json")])
        assert (tmp_path / f"{other}.json").is_file()
    evaluation(["compare", str(folder / "policy_learned.jsonl"), str(folder / "policy_always.jsonl")])
