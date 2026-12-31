"""Deduplicate, remove evaluation leaks and split into disjoint sets (SPEC-002 section 6)."""
import random

from src.data.text import normalize

SPLIT_ORDER = ("val", "test", "gate_dev", "gate_train", "train", "tm")


def dedupe(rows: list[dict], stats: dict) -> list[dict]:
    """Keep the first row per normalized source_text; count the rest in stats["dedupe_dropped"]."""
    seen: set[str] = set()
    out = []
    for r in rows:
        key = normalize(r["source_text"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    stats["dedupe_dropped"] = stats.get("dedupe_dropped", 0) + len(rows) - len(out)
    return out


def remove_leaks(rows: list[dict], banned: set[str], stats: dict) -> list[dict]:
    """Drop a row whose normalized English or Kannada is in `banned`; count in stats["leaks_dropped"]."""
    out = [r for r in rows if normalize(r["source_text"]) not in banned and normalize(r["target_text"]) not in banned]
    stats["leaks_dropped"] = stats.get("leaks_dropped", 0) + len(rows) - len(out)
    return out


def _apportion(total: int, weights: dict[str, int]) -> dict[str, int]:
    """Largest-remainder shares of `total`, proportional to weights; ties broken by name."""
    wsum = sum(weights.values())
    if wsum == 0 or total <= 0:
        return {k: 0 for k in weights}
    exact = {k: total * w / wsum for k, w in weights.items()}
    quota = {k: int(v) for k, v in exact.items()}
    left = total - sum(quota.values())
    for k in sorted(weights, key=lambda k: (-(exact[k] - quota[k]), k))[:left]:
        quota[k] += 1
    return quota


def split(rows: list[dict], sizes: dict[str, int], seed: int = 42,
          strict: dict[str, float] | None = None) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Disjoint splits, stratified by corpus_source, deterministic for a given row set.

    Splits are filled in SPLIT_ORDER. Each row's normalized English and Kannada are
    claimed by the split that takes it; later rows sharing either text are skipped,
    so no sentence appears twice anywhere. `strict` maps a split name to a minimum
    align_score for the rows it may draw from. Returns (splits, shortfall) where
    shortfall maps a split name to its missing rows.
    """
    strict = strict or {}
    ordered = sorted(rows, key=lambda r: (r["id"], normalize(r["source_text"]), r["target_text"]))
    random.Random(seed).shuffle(ordered)
    taken = [False] * len(ordered)
    used: set[str] = set()
    splits: dict[str, list[dict]] = {}
    shortfall: dict[str, int] = {}

    def claim(i: int, chosen: list[int]) -> bool:
        r = ordered[i]
        ks = {normalize(r["source_text"]), normalize(r["target_text"])}
        if ks & used:
            return False
        used.update(ks)
        taken[i] = True
        chosen.append(i)
        return True

    for name in SPLIT_ORDER:
        size = sizes.get(name, 0)
        floor = strict.get(name)
        eligible = [i for i, r in enumerate(ordered)
                    if not taken[i] and (floor is None or r["align_score"] >= floor)]
        by_source: dict[str, list[int]] = {}
        for i in eligible:
            by_source.setdefault(ordered[i]["corpus_source"], []).append(i)
        quota = _apportion(size, {s: len(v) for s, v in by_source.items()})
        chosen: list[int] = []
        for s in sorted(by_source):
            got = 0
            for i in by_source[s]:
                if got >= quota[s]:
                    break
                if claim(i, chosen):
                    got += 1
        for i in eligible:  # top up from any source if a source ran short (duplicate texts skipped)
            if len(chosen) >= size:
                break
            if not taken[i]:
                claim(i, chosen)
        splits[name] = [ordered[i] for i in sorted(chosen)]
        shortfall[name] = max(0, size - len(chosen))
    return splits, shortfall
