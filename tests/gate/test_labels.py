import json
import random

import pytest

from src.evaluation import metrics
from src.gate import labels
from src.gate.features import features

REF = "ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು"
NEAR = "ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು"
BAD = "ಬೇರೆ ಮಾತು"


def match(dense, number=1.0, name=1.0):
    return {"entry_id": "tm", "source_text": "a memory", "target_text": "ನೆನಪು", "dense_score": dense,
            "lexical_overlap": 0.4, "number_match": number, "name_match": name,
            "length_ratio": 0.9}


def pred(id, output, accepted=False, matches=None, reference=REF):
    return {"id": id, "source_text": f"sentence {id}", "reference": reference, "output": output,
            "matches": matches or [], "accepted": accepted}


def write(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def write_split(folder, n=60, seed=0, noise=0.0, cut=0.75):
    """Made-up predictions where the example helps exactly when dense_score >= cut.

    Every 10th row has no match and every 13th an example that does not fit.
    """
    rng = random.Random(seed)
    adapter_none, retrieved, none = [], [], []
    for i in range(n):
        id = f"s{i:03d}"
        dense = round(rng.uniform(0.5, 1.0), 3)
        good = (dense >= cut) != (rng.random() < noise)
        matches = [] if i % 10 == 9 else [match(dense)]
        usable = bool(matches) and i % 13 != 12
        base = NEAR if good else REF
        base = BAD if good else base
        with_ = REF if good else BAD
        adapter_none.append(pred(id, base))
        retrieved.append(pred(id, with_ if usable else base, usable, matches))
        none.append(pred(id, NEAR if usable else base))
    write(folder, "adapter_none", adapter_none)
    write(folder, "retrieved", retrieved)
    write(folder, "untuned", none)


@pytest.fixture
def dirs(tmp_path):
    predictions = tmp_path / "predictions"
    write_split(predictions / "run-a" / "gate_train", 80, seed=1)
    write_split(predictions / "run-a" / "gate_dev", 60, seed=2)
    return {"predictions_dir": predictions, "out_dir": tmp_path / "gate"}


def small():
    """a: example better; b: worse; c: same; d: unusable, whose retrieved output must be ignored."""
    one, two = [match(0.9)], [match(0.8)]
    adapter_none = [pred("a", BAD), pred("b", REF), pred("c", NEAR), pred("d", BAD)]
    retrieved = [pred("a", REF, True, one), pred("b", BAD, True, two), pred("c", NEAR, True, one),
                 pred("d", REF, False, one)]
    return adapter_none, retrieved


def test_headroom_on_a_hand_made_case():
    adapter_none, retrieved = small()
    result = labels.headroom(retrieved, adapter_none)
    refs = [REF] * 4
    never = metrics.chrfpp([BAD, REF, NEAR, BAD], refs)
    always = metrics.chrfpp([REF, BAD, NEAR, BAD], refs)
    perfect = metrics.chrfpp([REF, REF, NEAR, BAD], refs)
    assert result["never"] == pytest.approx(never)
    assert result["always"] == pytest.approx(always)
    assert result["perfect"] == pytest.approx(perfect)
    assert result["room"] == pytest.approx(perfect - max(never, always))
    assert (result["better"], result["same"], result["worse"]) == (1, 1, 1)
    assert (result["n"], result["usable"]) == (4, 3)


def test_headroom_with_another_fallback_keeps_unusable_rows_adapter_none():
    adapter_none, retrieved = small()
    none = [pred(r["id"], NEAR) for r in adapter_none]
    result = labels.headroom(retrieved, none, adapter_none)
    refs = [REF] * 4
    assert result["never"] == pytest.approx(metrics.chrfpp([NEAR, NEAR, NEAR, BAD], refs))
    assert result["always"] == pytest.approx(metrics.chrfpp([REF, BAD, NEAR, BAD], refs))


def test_headroom_refuses_mismatched_ids():
    adapter_none, retrieved = small()
    with pytest.raises(ValueError, match="ids"):
        labels.headroom(retrieved, adapter_none[:-1])


def test_label_files(dirs):
    write_split(dirs["predictions_dir"] / "run-a" / "gate_train", 30, seed=1)
    labels.build("run-a", **dirs)
    folder = dirs["predictions_dir"] / "run-a" / "gate_train"
    retrieved = read(folder / "retrieved.jsonl")
    adapter_none = read(folder / "adapter_none.jsonl")
    rows = read(dirs["out_dir"] / "run-a" / "gate_train.jsonl")
    assert [r["id"] for r in rows] == [r["id"] for r in retrieved]
    for row, pred_, base in zip(rows, retrieved, adapter_none):
        assert set(row) == {"id", "features", "chrf_with", "chrf_without", "usable"}
        assert row["usable"] is pred_["accepted"]
        assert row["chrf_without"] == metrics.sentence_chrfpp(base["output"], REF)
        if pred_["matches"]:
            assert row["features"] == features(pred_["source_text"], pred_["matches"])
        else:
            assert row["features"] is None
        expected = pred_["output"] if row["usable"] else base["output"]
        assert row["chrf_with"] == metrics.sentence_chrfpp(expected, REF)
    assert (dirs["out_dir"] / "run-a" / "gate_dev.jsonl").is_file()


def test_report_is_printed_and_saved(dirs, capsys):
    labels.main(["--run", "run-a", "--predictions", str(dirs["predictions_dir"]),
                 "--out", str(dirs["out_dir"])])
    saved = json.loads((dirs["out_dir"] / "run-a" / "report.json").read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == saved
    assert set(saved["headroom_gate_dev"]) == {"adapter_none", "untuned"}
    for split, n in (("gate_train", 80), ("gate_dev", 60)):
        info = saved["splits"][split]
        assert info["rows"] == n
        assert info["usable_share"] == info["usable"] / n
        assert set(info["labels"]) == {"0", "2", "5"}
        for counts in info["labels"].values():
            assert counts["positive"] + counts["negative"] == info["usable"]
    assert saved["stop"] == {"room_under_1": False, "one_class_at_every_margin": False,
                             "stop": False}


@pytest.mark.parametrize("cut, room, one_class", [(0.0, True, True), (0.75, False, False)])
def test_stop_conditions(tmp_path, cut, room, one_class):
    for split, seed in (("gate_train", 1), ("gate_dev", 2)):
        write_split(tmp_path / "p" / "run-a" / split, 60, seed=seed, cut=cut)
    report = labels.build("run-a", tmp_path / "p", tmp_path / "g")
    assert report["stop"] == {"room_under_1": room, "one_class_at_every_margin": one_class,
                              "stop": room or one_class}


@pytest.mark.parametrize("split, name", [("gate_train", "adapter_none"), ("gate_dev", "untuned"),
                                         ("gate_dev", "retrieved")])
@pytest.mark.parametrize("change", ["missing", "extra"])
def test_mismatched_ids_raise_and_nothing_is_written(dirs, split, name, change):
    folder = dirs["predictions_dir"] / "run-a" / split
    rows = read(folder / f"{name}.jsonl")
    rows = rows[1:] if change == "missing" else rows + [pred("zzz", REF)]
    write(folder, name, rows)
    with pytest.raises(ValueError, match="ids"):
        labels.build("run-a", **dirs)
    assert not dirs["out_dir"].exists()


def test_different_references_raise(dirs):
    folder = dirs["predictions_dir"] / "run-a" / "gate_dev"
    rows = read(folder / "adapter_none.jsonl")
    rows[0]["reference"] = BAD
    write(folder, "adapter_none", rows)
    with pytest.raises(ValueError, match="reference"):
        labels.build("run-a", **dirs)


def test_stats_give_the_corpus_score_on_nfc_text():
    # U+0CC6 U+0CD5 composes to U+0CC7 under NFC.
    outputs = ["ಕ\u0cc6\u0cd5ಲಸ ಮಾಡು", REF, "", NEAR]
    references = ["ಕ\u0cc7ಲಸ ಮಾಡು", REF, BAD, REF]
    stats = labels.chrf_stats(outputs, references)
    assert stats.shape[0] == 4
    for keep in ([0, 1, 2, 3], [0], [2], [1, 3], [0, 0, 2]):
        expected = metrics.chrfpp([outputs[i] for i in keep], [references[i] for i in keep])
        assert labels.corpus_from_stats(stats[keep]) == expected
    assert labels.corpus_from_stats(stats[[0]]) == pytest.approx(100.0)
