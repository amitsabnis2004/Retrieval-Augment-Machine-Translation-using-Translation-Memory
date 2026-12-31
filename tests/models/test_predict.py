import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
from IndicTransToolkit import IndicProcessor

from src.evaluation.score import load_predictions
from src.models import predict as predict_module
from src.models.predict import predict, random_offers
from src.models.translation import TranslationService
from tests.models.test_translation import TOO_LONG, FakeModel, FakeTokenizer

ROOT = Path(__file__).resolve().parents[2]
WORDS = "alpha beta gamma delta river house green stone cloud table".split()


class BatchModel(FakeModel):
    """The output depends on the whole batch, as beam search can; may stop after some calls."""

    def __init__(self, stop_after=None):
        super().__init__()
        self.stop_after = stop_after

    def generate(self, input_ids, **kwargs):
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise RuntimeError("crash")
        self.calls.append((self.on, list(input_ids)))
        return [f"{s} size {len(input_ids)} first {len(input_ids[0])}" for s in input_ids]


class EchoTokenizer(FakeTokenizer):
    def batch_decode(self, out, **kwargs):
        return [s.split("### ")[-1].removeprefix("eng_Latn kan_Knda ") for s in out]


def service(stop_after=None):
    return TranslationService(BatchModel(stop_after), EchoTokenizer(),
                              IndicProcessor(inference=True), IndicProcessor(inference=False))


def match(i, dense=0.8):
    return {"entry_id": f"tm{i}", "source_text": f"memory {WORDS[i % 10]}",
            "target_text": "ತಡವಾಗಿದೆ", "dense_score": dense}


def example_rows(n=23):
    rng = random.Random(1)
    rows = []
    for i in range(n):
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 12)))
        matches = [] if i % 7 == 3 else [match(i), match(i + 100, 0.6)]
        if i == 5:
            matches = [{**TOO_LONG, "entry_id": "long"}]
        rows.append({"id": f"r{i:02d}", "source_text": f"{text} row", "target_text": "ಪದ",
                     "domain": "general", "matches": matches})
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


@pytest.fixture
def dirs(tmp_path):
    for split in ("val", "gate_train", "gate_dev", "test"):
        write(tmp_path / "examples" / f"{split}.jsonl", example_rows())
    for run in ("run-a", "run-b"):
        adapter = tmp_path / "runs" / run / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").write_bytes(run.encode())
    return {"examples_dir": tmp_path / "examples", "out_dir": tmp_path / "out",
            "runs_dir": tmp_path / "runs"}


def run(dirs, system="retrieved", name="run-a", split="val", svc=None, **kwargs):
    options = {"batch_size": 4, "save_every": 8, **kwargs}
    return predict(name, split, system, service=svc or service(), **dirs, **options)


@pytest.mark.parametrize("system", list(predict_module.SYSTEMS))
def test_output_is_in_split_order_and_scoreable(dirs, system):
    svc = service()
    path = run(dirs, system, svc=svc)
    assert path == dirs["out_dir"] / "run-a" / "val" / f"{system}.jsonl"
    rows = load_predictions(path)
    assert [r["id"] for r in rows] == [r["id"] for r in example_rows()]
    assert all(r["reference"] == "ಪದ" for r in rows)
    assert not list(path.parent.glob("*progress*"))


def test_rows_are_translated_in_length_order(dirs):
    svc = service()
    run(dirs, "untuned", svc=svc)
    queries = [len(s.removeprefix("eng_Latn kan_Knda ")) for _, batch in svc.model.calls for s in batch]
    assert queries == sorted(queries)


def test_matches_and_accepted_per_system(dirs):
    source = example_rows()
    out = {s: load_predictions(run(dirs, s)) for s in predict_module.SYSTEMS}
    for name in ("untuned", "adapter_none"):
        assert all(r["matches"] == [] and r["accepted"] is False for r in out[name])
    checker = service()
    for row, got in zip(source, out["retrieved"]):
        assert got["matches"] == row["matches"]
        assert got["accepted"] is bool(checker.fitting(row["source_text"], row["matches"][:1]))
    kept = ("id", "matches", "accepted")
    assert [[r[k] for k in kept] for r in out["untuned_retrieved"]] == \
           [[r[k] for k in kept] for r in out["retrieved"]]
    accepted = {r["id"]: r["accepted"] for r in out["retrieved"]}
    assert accepted["r00"] and not accepted["r03"] and not accepted["r05"]
    for row, got in zip(source, out["random"]):
        assert len(got["matches"]) == 1
        assert got["accepted"] is bool(checker.fitting(row["source_text"], got["matches"]))
        assert got["matches"][0] not in row["matches"][:1]


def test_the_adapter_is_on_only_where_it_should_be(dirs):
    for system, expected in (("untuned", {False}), ("adapter_none", {True}), ("retrieved", {True}),
                             ("untuned_retrieved", {False})):
        svc = service()
        run(dirs, system, svc=svc)
        assert {on for on, _ in svc.model.calls} == expected


def test_the_untuned_model_gets_the_same_input_as_the_trained_one(dirs):
    inputs = []
    for system in ("retrieved", "untuned_retrieved"):
        svc = service()
        run(dirs, system, svc=svc)
        inputs.append([batch for _, batch in svc.model.calls])
    assert inputs[0] == inputs[1]
    assert any("### " in s for batch in inputs[1] for s in batch)


def test_random_offers_are_fixed_and_never_own():
    rows = example_rows(40)
    offers = random_offers(rows)
    assert offers == random_offers(rows)
    firsts = [r["matches"][0] for r in rows if r["matches"]]
    for row, offer in zip(rows, offers):
        assert len(offer) == 1 and offer[0] in firsts
        assert offer[0] not in row["matches"][:1]
    assert offers != random_offers(rows, seed=1)


def test_random_offers_skip_a_donor_with_the_same_example():
    rows = [{"matches": [match(1)]}, {"matches": [match(1)]}, {"matches": [match(2)]},
            {"matches": []}]
    for seed in range(20):
        offers = random_offers(rows, seed)
        assert offers[0] == offers[1] == [match(2)]
        assert offers[2] == [match(1)]
        assert offers[3]


def test_random_offers_without_any_other_match():
    assert random_offers([{"matches": []}, {"matches": []}]) == [[], []]
    assert random_offers([{"matches": [match(1)]}, {"matches": []}]) == [[], [match(1)]]


@pytest.mark.parametrize("system", ["retrieved", "random", "adapter_none"])
@pytest.mark.parametrize("stop_after", [1, 3, 5])
def test_resume_gives_the_same_file_with_the_same_batches(dirs, system, stop_after):
    whole = service()
    expected = run(dirs, system, name="run-a", svc=whole).read_bytes()
    path = dirs["out_dir"] / "run-a" / "val" / f"{system}.jsonl"
    path.unlink()
    with pytest.raises(RuntimeError):
        run(dirs, system, svc=service(stop_after), save_every=4)
    assert not path.exists()
    again = service()
    assert run(dirs, system, svc=again, save_every=4).read_bytes() == expected
    assert all(call in whole.model.calls for call in again.model.calls)


@pytest.mark.parametrize("damage", [b'{"id": "r', b"\x00\x00\x00", b'{"id": "\xe0\xb2',
                                    b"\x00\x00\n"])
def test_a_half_written_line_does_not_corrupt_the_file(dirs, damage):
    expected = run(dirs).read_bytes()
    path = dirs["out_dir"] / "run-a" / "val" / "retrieved.jsonl"
    path.unlink()
    with pytest.raises(RuntimeError):
        run(dirs, svc=service(4))
    (progress,) = path.parent.glob("*progress*")
    with progress.open("ab") as f:
        f.write(damage)
    assert run(dirs).read_bytes() == expected


def test_a_partly_saved_batch_is_translated_again(dirs):
    expected = run(dirs).read_bytes()
    path = dirs["out_dir"] / "run-a" / "val" / "retrieved.jsonl"
    path.unlink()
    with pytest.raises(RuntimeError):
        run(dirs, svc=service(4))
    (progress,) = path.parent.glob("*progress*")
    lines = progress.read_bytes().split(b"\n")[:-1]
    progress.write_bytes(b"\n".join(lines[:-2]) + b"\n")
    assert run(dirs).read_bytes() == expected


def stale(dirs, **changes):
    """Leave progress behind, apply `changes` to the next run, return the batches it translated."""
    with pytest.raises(RuntimeError):
        run(dirs, svc=service(4))
    svc = service()
    run(dirs, svc=svc, **changes)
    return sum(len(batch) for _, batch in svc.model.calls)


@pytest.mark.parametrize("changes", [{"name": "run-b"}, {"system": "random"}, {"split": "gate_dev"},
                                     {"batch_size": 5}])
def test_progress_of_another_run_is_not_reused(dirs, changes):
    name, system, split = (changes.get(k, d) for k, d in
                           (("name", "run-a"), ("system", "retrieved"), ("split", "val")))
    with pytest.raises(RuntimeError):
        run(dirs, svc=service(4))
    # Even when the file is copied to the other run's place.
    (progress,) = (dirs["out_dir"] / "run-a" / "val").glob("*progress*")
    target = dirs["out_dir"] / name / split / f"{system}.progress.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(progress.read_bytes())
    svc = service()
    run(dirs, system, name=name, split=split, svc=svc,
        batch_size=changes.get("batch_size", 4))
    assert sum(len(batch) for _, batch in svc.model.calls) == len(example_rows())


def test_changed_input_or_adapter_is_not_reused(dirs):
    with pytest.raises(RuntimeError):
        run(dirs, svc=service(4))
    rows = example_rows()
    rows[0]["source_text"] = "changed row"
    write(dirs["examples_dir"] / "val.jsonl", rows)
    svc = service()
    path = run(dirs, svc=svc)
    assert sum(len(batch) for _, batch in svc.model.calls) == len(rows)
    path.unlink()
    with pytest.raises(RuntimeError):
        run(dirs, svc=service(4))
    (dirs["runs_dir"] / "run-a" / "adapter" / "adapter_model.safetensors").write_bytes(b"new")
    svc = service()
    run(dirs, svc=svc)
    assert sum(len(batch) for _, batch in svc.model.calls) == len(rows)


def test_a_finished_file_is_not_overwritten(dirs):
    path = run(dirs)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        run(dirs)
    assert path.read_bytes() == before


def test_test_split_is_refused(dirs):
    with pytest.raises(ValueError, match="test"):
        run(dirs, split="test")
    with pytest.raises(SystemExit):
        predict_module.main(["--run", "run-a", "--split", "test", "--system", "untuned"])
    assert not dirs["out_dir"].exists()


def test_a_missing_adapter_is_an_error(dirs):
    with pytest.raises(FileNotFoundError, match="adapter"):
        run(dirs, name="run-c")


def test_duplicate_ids_are_refused(dirs):
    write(dirs["examples_dir"] / "val.jsonl", example_rows() + example_rows()[:1])
    with pytest.raises(ValueError, match="r00"):
        run(dirs)


@pytest.mark.parametrize("system, has_adapter", [("untuned", False), ("retrieved", True)])
def test_the_untuned_system_loads_no_adapter(dirs, monkeypatch, system, has_adapter):
    loaded = []

    def load(adapter_dir, device="cuda"):
        loaded.append((adapter_dir, device))
        return service()

    monkeypatch.setattr(TranslationService, "load", load)
    predict("run-a", "val", system, device="cpu", **dirs)
    expected = dirs["runs_dir"] / "run-a" / "adapter" if has_adapter else None
    assert loaded == [(expected, "cpu")]


def test_importing_does_not_load_torch():
    code = ("import sys, src.models.predict, src.gate.labels, src.gate.train, src.gate.policies; "
            "print('torch' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                          check=True)
    assert done.stdout.strip() == "False"
