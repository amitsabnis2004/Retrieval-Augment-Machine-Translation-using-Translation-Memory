import random

from common import bootstrap_diff, chrfpp

REFS = [
    "ರೈತರು ಬೆಳೆಗಳನ್ನು ರಕ್ಷಿಸುತ್ತಾರೆ",
    "ಸಭೆ ಹತ್ತು ಗಂಟೆಗೆ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ",
    "ಮಳೆ ಜೋರಾಗಿ ಬರುತ್ತಿದೆ",
    "ನಾನು ಶಾಲೆಗೆ ಹೋಗುತ್ತೇನೆ",
    "ಅವನು ಪುಸ್ತಕ ಓದುತ್ತಿದ್ದಾನೆ",
    "ನಮ್ಮ ಊರು ಬಹಳ ಸುಂದರವಾಗಿದೆ",
]


def test_chrfpp_identical():
    assert chrfpp(["ರೈತ"], ["ರೈತ"]) == 100


def test_bootstrap_identical_systems():
    assert bootstrap_diff(REFS, REFS, REFS) == (0.0, 0.0, 0.0)


def test_bootstrap_positive_low_bound():
    rng = random.Random(0)
    refs = [" ".join(rng.choice("ಅಆಇಈಉಊಕಖಗಘ") * rng.randint(2, 5) for _ in range(5)) for _ in range(20)]
    bad = [" ".join(rng.choice("ಮಯರಲವಶಷಸಹ") * rng.randint(2, 5) for _ in range(5)) for _ in range(20)]
    diff, low, high = bootstrap_diff(refs, bad, refs)
    assert diff > 0 and low > 0 and high >= low


def test_levenshtein_kitten_sitting():
    from tokens import levenshtein

    assert levenshtein("kitten", "sitting") == 3


def test_cer_identical_is_zero():
    from tokens import cer

    assert cer(["ರೈತ ಬೆಳೆ"], ["ರೈತ ಬೆಳೆ"]) == 0.0


def test_read_marks_and_subsets(tmp_path):
    from baseline import read_marks, subset_scores
    p = tmp_path / "check.csv"
    p.write_text("id,score,src,ex_src,ex_tgt,ok\na,0.8,x,y,z,1\nb,0.8,x,y,z,0\nc,0.8,x,y,z,\n", encoding="utf-8-sig")
    marks = read_marks(p)
    assert marks == {"a": True, "b": False}
    rows = [{"id": "a", "ref": "ರೈತ"}, {"id": "b", "ref": "ಮಳೆ"}, {"id": "c", "ref": "ಹೊಲ"}]
    s = subset_scores(rows, ["ರೈತ", "ಬೆಳೆ", "ಹೊಲ"], marks)
    assert s["marked_useful"] == {"n": 1, "chrfpp": 100.0}
    assert s["marked_not_useful"]["n"] == 1 and s["marked_not_useful"]["chrfpp"] < 100
