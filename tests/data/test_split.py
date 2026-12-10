import random
from collections import Counter

from src.data.split import dedupe, remove_leaks, split
from src.data.text import normalize, pair_id

SIZES = {"val": 10, "test": 10, "gate_dev": 5, "gate_train": 10, "train": 20, "tm": 50}


def make_row(i, source="a", score=0.9, en=None, kn=None):
    en = en if en is not None else f"Sentence number {i} of source {source}."
    kn = kn if kn is not None else f"ವಾಕ್ಯ ಸಂಖ್ಯೆ {i} ಮೂಲ {source}"
    return {"id": pair_id(en), "source_text": en, "target_text": kn, "domain": "general",
            "corpus_source": source, "align_score": score}


def pool(n_a=150, n_b=50, score=0.9):
    return [make_row(i, "a", score) for i in range(n_a)] + [make_row(i, "b", score) for i in range(n_b)]


def keys(rows):
    return {normalize(r["source_text"]) for r in rows} | {normalize(r["target_text"]) for r in rows}


def test_dedupe_case_and_punctuation():
    rows = [make_row(0, en="Hello, World!"), make_row(1, en="hello world"), make_row(2, en="Another one.")]
    stats = {}
    out = dedupe(rows, stats)
    assert [r["source_text"] for r in out] == ["Hello, World!", "Another one."]
    assert stats["dedupe_dropped"] == 1


def test_remove_leaks_either_side():
    rows = [make_row(0, en="Banned english.", kn="ಬೇರೆ ವಾಕ್ಯ ಒಂದು"),
            make_row(1, en="Fine english.", kn="ನಿಷೇಧಿತ ಕನ್ನಡ"),
            make_row(2, en="Clean row.", kn="ಶುದ್ಧ ಸಾಲು")]
    banned = {normalize("banned english"), normalize("ನಿಷೇಧಿತ ಕನ್ನಡ")}
    stats = {}
    out = remove_leaks(rows, banned, stats)
    assert [r["source_text"] for r in out] == ["Clean row."]
    assert stats["leaks_dropped"] == 2


def test_split_sizes_and_shortfall():
    # 200 rows; 55 + 50 = 105 needed before tm, tm wants 50 more than the 145 left
    sizes = dict(SIZES, tm=500)
    splits, shortfall = split(pool(), sizes)
    for name in ("val", "test", "gate_dev", "gate_train", "train"):
        assert len(splits[name]) == sizes[name]
        assert name not in shortfall or shortfall[name] == 0
    assert len(splits["tm"]) == 200 - 55
    assert shortfall["tm"] == 500 - 145


def test_split_disjoint_after_normalization():
    rows = pool(60, 20)
    # same sentence in a different case and punctuation, and a shared Kannada side
    rows += [make_row(1000 + i, "a", en=r["source_text"].upper() + "!!", kn=r["target_text"]) for i, r in enumerate(rows[:40])]
    splits, _ = split(rows, SIZES)
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (keys(splits[a]) & keys(splits[b])), (a, b)
    for name, part in splits.items():
        assert len(keys(part)) == 2 * len(part), name  # no repeated sentence inside a split either


def test_split_stratified():
    rows = pool(150, 50)
    splits, _ = split(rows, SIZES)
    for name, part in splits.items():
        counts = Counter(r["corpus_source"] for r in part)
        expected_b = len(part) * 50 / 200
        assert abs(counts["b"] - expected_b) <= 2, (name, counts)
        assert abs(counts["a"] - (len(part) - expected_b)) <= 2, (name, counts)


def test_split_strict_val_test():
    rng = random.Random(1)
    rows = [make_row(i, "a" if i % 2 else "b", score=rng.choice([0.76, 0.79, 0.81, 0.9])) for i in range(300)]
    splits, _ = split(rows, SIZES, strict={"val": 0.80, "test": 0.80})
    assert splits["val"] and splits["test"]
    for name in ("val", "test"):
        assert all(r["align_score"] >= 0.80 for r in splits[name])


def test_split_deterministic():
    rows = pool(80, 40)
    a, sa = split(rows, SIZES)
    shuffled = rows[:]
    random.Random(7).shuffle(shuffled)
    b, sb = split(shuffled, SIZES)
    assert sa == sb
    for name in a:
        assert [r["id"] for r in a[name]] == [r["id"] for r in b[name]]
