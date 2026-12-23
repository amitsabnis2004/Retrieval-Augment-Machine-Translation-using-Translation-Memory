"""Gate input from the retrieval signals only, so the decision comes before translation (SPEC-006)."""
import math

from src.data.text import normalize

SIGNALS = ("dense_score", "lexical_overlap", "number_match", "name_match", "length_ratio")
FEATURES = SIGNALS + ("score_gap", "n_close", "query_words")
CLOSE_SCORE = 0.75


def _signal(match: dict, name: str) -> float:
    value = match.get(name)
    if value is None or math.isnan(value):
        raise ValueError(f"Gate feature {name!r} is missing or not a number.")
    return float(value)


def features(text: str, matches: list[dict]) -> list[float]:
    """Values in the order of FEATURES. "First" is rank 1 as given, so score_gap can be negative."""
    if not matches:
        raise ValueError("Gate features need at least one match.")
    signals = [_signal(matches[0], name) for name in SIGNALS]
    scores = [_signal(m, "dense_score") for m in matches]
    gap = scores[0] - scores[1] if len(scores) > 1 else scores[0]
    n_close = sum(score >= CLOSE_SCORE for score in scores)
    return signals + [gap, float(n_close), float(len(normalize(text).split()))]
