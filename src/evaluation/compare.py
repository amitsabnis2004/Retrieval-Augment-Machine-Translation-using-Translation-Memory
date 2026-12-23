"""Compare two predictions files, paired by id. Difference is always A minus B."""
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

from src.evaluation import metrics
from src.evaluation.score import load_predictions

_METRICS = {"chrfpp": CHRF(word_order=2), "bleu": BLEU()}


def paired_bootstrap(
    a: list[str],
    b: list[str],
    references: list[str],
    metric: str = "chrfpp",
    n: int = 1000,
    seed: int = 42,
) -> dict:
    """95% interval of the corpus-score difference over paired resamples.

    Per-sentence n-gram counts are computed once and summed for each resample, which
    gives the same corpus score as re-scoring the text. sacrebleu has no public API
    for this, so the two private methods it uses itself are called.
    """
    if not len(a) == len(b) == len(references) or not references:
        raise ValueError("a, b and references must have the same non-zero length")
    scorer = _METRICS[metric]
    refs = [metrics.nfc(references)]
    stats_a = np.array(scorer._extract_corpus_statistics(metrics.nfc(a), refs))
    stats_b = np.array(scorer._extract_corpus_statistics(metrics.nfc(b), refs))

    def difference(index) -> float:
        first, second = (
            scorer._compute_score_from_stats(s[index].sum(axis=0).tolist()).score
            for s in (stats_a, stats_b)
        )
        return first - second

    rng = np.random.default_rng(seed)
    size = len(references)
    diffs = [difference(rng.integers(0, size, size)) for _ in range(n)]
    low, high = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
    return {
        "difference": difference(slice(None)),
        "low": low,
        "high": high,
        "significant": low > 0 or high < 0,
    }


def _paired_rows(a: Path, b: Path) -> tuple[list[dict], list[dict]]:
    rows_a = load_predictions(a)
    by_id = {r["id"]: r for r in load_predictions(b)}
    ids_a = {r["id"] for r in rows_a}
    for missing, path in ((ids_a - by_id.keys(), b), (by_id.keys() - ids_a, a)):
        if missing:
            raise ValueError(f"ids differ: missing from {path}: {', '.join(sorted(missing))}")
    rows_b = [by_id[r["id"]] for r in rows_a]
    for x, y in zip(rows_a, rows_b):
        if metrics.nfc([x["reference"]]) != metrics.nfc([y["reference"]]):
            raise ValueError(f"references differ for id '{x['id']}'")
    return rows_a, rows_b


def _group(pairs: list[tuple[dict, dict]]) -> dict:
    if not pairs:
        return {"n": 0, **dict.fromkeys(_METRICS)}
    a = [x["output"] for x, _ in pairs]
    b = [y["output"] for _, y in pairs]
    references = [x["reference"] for x, _ in pairs]
    return {"n": len(pairs), **{m: paired_bootstrap(a, b, references, metric=m) for m in _METRICS}}


def _is_matched(row: dict, min_score: float) -> bool:
    return row["accepted"] and (not min_score or row["matches"][0]["dense_score"] >= min_score)


def compare_files(a: Path, b: Path, min_score: float = 0.0) -> dict:
    """Groups follow the `accepted` flag of file A and, if min_score is set, the dense_score of
    its first match."""
    pairs = list(zip(*_paired_rows(a, b)))
    gaps = [
        metrics.sentence_chrfpp(x["output"], x["reference"])
        - metrics.sentence_chrfpp(y["output"], y["reference"])
        for x, y in pairs
    ]
    matched = [p for p in pairs if _is_matched(p[0], min_score)]
    return {
        "a": str(a),
        "b": str(b),
        "bleu_signature": metrics.bleu_signature(),
        "min_score": min_score,
        "match_share": len(matched) / len(pairs),
        "all": _group(pairs),
        "matched": _group(matched),
        "unmatched": _group([p for p in pairs if not _is_matched(p[0], min_score)]),
        "sentence_shares": {
            "a_better": sum(g > 0 for g in gaps) / len(gaps),
            "equal": sum(g == 0 for g in gaps) / len(gaps),
            "a_worse": sum(g < 0 for g in gaps) / len(gaps),
        },
    }
