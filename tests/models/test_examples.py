import json
import subprocess
import sys
from pathlib import Path

import pytest
from IndicTransToolkit import IndicProcessor

from src.data.text import normalize
from src.models import examples
from src.models.context import ContextBuilder

ROOT = Path(__file__).resolve().parents[2]


class WordTokenizer:
    def __call__(self, text, truncation=False, **kwargs):
        return {"input_ids": text.split()}


def builder(max_len=256):
    return ContextBuilder(WordTokenizer(), IndicProcessor(inference=True),
                          IndicProcessor(inference=False), max_len)


def match(n, score):
    return {"entry_id": f"tm{n}", "source_text": f"Stored sentence {n}.",
            "target_text": "ಉಳಿಸಿದ ವಾಕ್ಯ.", "dense_score": score}


def row(i, score=None, text=None, matches=None):
    if matches is None:
        matches = [] if score is None else [match(i, score)]
    return {"id": f"r{i:04d}", "source_text": text or f"New sentence {i}.",
            "target_text": "ಹೊಸ ವಾಕ್ಯ.", "matches": matches}


def mixed_input():
    """40 close rows, 30 with a weak match, 10 with none, and two rows with placeholders."""
    rows = [row(i, 0.9) for i in range(40)]
    rows += [row(i, 0.6) for i in range(40, 70)]
    rows += [row(i) for i in range(70, 80)]
    rows += [row(80, 0.95, "Call 98765-43210 now."), row(81, None, "Come on 12/05/2024.")]
    return rows


def mix(rows, build, seed=examples.SEED):
    """The settings of run lora-r1, where not every match is good enough."""
    return examples.training_rows(rows, build, seed, close=0.65, per_control=8)


def kinds(out):
    return {k: [r for r in out if r["kind"] == k] for k in ("retrieved", "random", "none")}


def test_the_mix_is_80_10_10():
    out = mix(mixed_input(), builder())
    by = kinds(out)
    assert {k: len(v) for k, v in by.items()} == {"retrieved": 40, "random": 5, "none": 5}
    assert all(r["matches"] == [match(int(r["id"][1:]), 0.9)] for r in by["retrieved"])
    assert all(len(r["matches"]) == 1 for r in by["random"])
    assert all(r["matches"] == [] for r in by["none"])


def test_the_default_mix_is_90_5_5_and_takes_weak_matches():
    rows = [row(i, 0.5 if i % 2 else 0.9) for i in range(36)] + [row(i) for i in range(36, 50)]
    by = kinds(examples.training_rows(rows, builder()))
    assert {k: len(v) for k, v in by.items()} == {"retrieved": 36, "random": 2, "none": 2}


def test_same_seed_gives_the_same_rows():
    assert mix(mixed_input(), builder()) == mix(
        mixed_input(), builder())
    assert mix(mixed_input(), builder(), seed=1) != mix(
        mixed_input(), builder())


def test_no_row_twice_and_no_placeholder_row():
    out = mix(mixed_input(), builder())
    ids = [r["id"] for r in out]
    assert len(ids) == len(set(ids))
    assert not {"r0080", "r0081"} & set(ids)


def test_the_threshold_is_inclusive_and_only_the_first_match_counts():
    rows = [row(i, 0.65) for i in range(8)]
    rows.append(row(8, matches=[match(8, 0.6499), match(9, 0.99)]))
    rows += [row(i, 0.5) for i in range(9, 20)]
    by = kinds(mix(rows, builder()))
    assert [r["id"] for r in by["retrieved"]] == [f"r{i:04d}" for i in range(8)]


def test_a_close_match_that_does_not_fit_is_not_retrieved():
    long = {**match(99, 0.9), "source_text": "word " * 300}
    rows = [row(i, 0.9) for i in range(8)] + [row(8, matches=[long])] + [row(i) for i in range(9, 14)]
    by = kinds(mix(rows, builder()))
    assert len(by["retrieved"]) == 8
    assert all(r["matches"][0]["entry_id"] != "tm99" for r in by["retrieved"] + by["random"])


def test_a_random_match_is_never_the_rows_own():
    # Every other row's own (weak) first match is one of the eight donors.
    rows = [row(i, 0.9) for i in range(8)]
    rows += [row(i, matches=[match(i % 8, 0.5)]) for i in range(8, 200)]
    for seed in range(30):
        by = kinds(mix(rows, builder(), seed=seed))
        [r] = by["random"]
        own = int(r["id"][1:]) % 8
        assert r["matches"][0]["entry_id"] != f"tm{own}"


def test_a_random_example_that_does_not_fit_gives_way_to_another_row():
    rows = [row(i, 0.9) for i in range(16)]
    # Alone they fit in 30 words, with an example they do not.
    rows += [row(i, text=f"Sentence {i} " + "word " * 22) for i in range(16, 26)]
    rows += [row(i) for i in range(26, 29)]
    by = kinds(mix(rows, builder(max_len=30)))
    assert len(by["random"]) == 2 and len(by["none"]) == 2
    assert all(int(r["id"][1:]) >= 26 for r in by["random"])


@pytest.mark.parametrize("others", [[], [row(20)],
                                    [row(i, text="word " * 300) for i in range(20, 30)]])
def test_too_few_other_rows_fails_clearly(others):
    rows = [row(i, 0.9) for i in range(16)] + others
    with pytest.raises(ValueError, match="other rows"):
        mix(rows, builder())


class FakeRetriever:
    floor, pool, weights = 0.5, 50, {"dense_score": 1.0}

    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def search(self, text, k=5):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt
        self.calls += 1
        n = len(text)
        return [{"entry_id": f"tm{n}", "source_text": f"Stored {n}", "target_text": "ವಾಕ್ಯ",
                 "dense_score": 0.5 + (n % 5) / 10}][: k]


def make_dirs(tmp_path, n=23):
    data, tm = tmp_path / "data", tmp_path / "tm"
    data.mkdir()
    tm.mkdir()
    for name in ("train", "val", "test"):
        lines = "".join(json.dumps({"id": f"{name}{i:03d}", "source_text": "a" * (i + 1),
                                    "target_text": "ಪದ"}, ensure_ascii=False) + "\n"
                        for i in range(n))
        (data / f"{name}.jsonl").write_text(lines, encoding="utf-8", newline="\n")
    (tm / "tm.db").write_bytes(b"db")
    (tm / "tm.index").write_bytes(b"index")
    return data, tm


def run(data, tm, retriever, splits=("train",), **kwargs):
    examples.main(["--splits", *splits, "--data-dir", str(data), "--tm-dir", str(tm),
                   "--device", "cpu"],
                  load_retriever=lambda tm_dir, device: retriever, save_every=5, **kwargs)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_rows_get_their_matches_in_split_order(tmp_path):
    data, tm = make_dirs(tmp_path)
    run(data, tm, FakeRetriever(), ("train", "val"))
    out = read(data / "examples" / "train.jsonl")
    assert [r["id"] for r in out] == [f"train{i:03d}" for i in range(23)]
    assert out[0]["matches"] == FakeRetriever().search("a") and out[0]["target_text"] == "ಪದ"
    assert len(read(data / "examples" / "val.jsonl")) == 23


@pytest.mark.parametrize("tail", [b"", b'{"id": "train0', '{"id": "x", "t": "ಪ'.encode("utf-8")[:-1],
                                  b"\0" * 64])
def test_an_interrupted_run_resumes_to_the_same_file(tmp_path, tail):
    data, tm = make_dirs(tmp_path)
    out = data / "examples" / "train.jsonl"
    run(data, tm, FakeRetriever())
    whole = out.read_bytes()
    out.unlink()
    with pytest.raises(KeyboardInterrupt):
        run(data, tm, FakeRetriever(fail_after=13))
    assert len(read(out)) == 10
    with out.open("ab") as f:
        f.write(tail)
    again = FakeRetriever()
    run(data, tm, again)
    assert out.read_bytes() == whole and again.calls == 13


def test_a_finished_file_is_not_searched_again(tmp_path):
    data, tm = make_dirs(tmp_path)
    run(data, tm, FakeRetriever())
    again = FakeRetriever()
    run(data, tm, again)
    assert again.calls == 0


@pytest.mark.parametrize("change", ["split", "tm.db", "tm.index", "floor"])
def test_a_changed_input_stops_the_resume(tmp_path, change):
    data, tm = make_dirs(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run(data, tm, FakeRetriever(fail_after=13))
    out = data / "examples" / "train.jsonl"
    before = out.read_bytes()
    retriever = FakeRetriever()
    if change == "split":
        with (data / "train.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": "z", "source_text": "z", "target_text": "ಪದ"}) + "\n")
    elif change == "floor":
        retriever.floor = 0.6
    else:
        (tm / change).write_bytes(b"rebuilt")
    with pytest.raises(SystemExit, match="Delete"):
        run(data, tm, retriever)
    assert out.read_bytes() == before and retriever.calls == 0


def test_a_file_without_its_record_is_not_reused(tmp_path):
    data, tm = make_dirs(tmp_path)
    run(data, tm, FakeRetriever())
    (data / "examples" / "train.meta.json").unlink()
    with pytest.raises(SystemExit, match="Delete"):
        run(data, tm, FakeRetriever())


@pytest.mark.parametrize("split", ["test", "TEST", "../test", "tm"])
def test_test_and_unknown_splits_are_refused(tmp_path, split):
    data, tm = make_dirs(tmp_path)
    with pytest.raises(SystemExit):
        run(data, tm, FakeRetriever(), ("train", split))
    assert not (data / "examples").exists()


@pytest.mark.parametrize("field", ["source_text", "target_text"])
def test_a_match_equal_to_its_own_row_stops_the_run(tmp_path, field):
    data, tm = make_dirs(tmp_path)

    class Leaking(FakeRetriever):
        def search(self, text, k=5):
            [m] = super().search(text, k)
            own = text.upper() + "." if field == "source_text" else "ಪದ."
            assert normalize(own) == normalize(text if field == "source_text" else "ಪದ")
            return [{**m, field: own}]

    with pytest.raises(SystemExit, match="own"):
        run(data, tm, Leaking())


def test_importing_loads_neither_torch_nor_faiss():
    code = ("import sys, src.models.examples, src.models.train; "
            "print(any(m in sys.modules for m in ('torch', 'faiss')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "False"
