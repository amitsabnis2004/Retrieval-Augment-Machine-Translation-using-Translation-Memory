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
