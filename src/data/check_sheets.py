"""Hand-check sheets for the alignment threshold and AC-5 (SPEC-002 Task 7).

    python -m src.data.check_sheets --scale review1            # threshold sheet from data/processed/pool_scored.jsonl
    python -m src.data.check_sheets --scale review1 --ac5      # TM and test sheets, after the full build
    python -m src.data.check_sheets --scale review1 --recheck  # second sheet, by source and score
    python -m src.data.check_sheets --count data/checks/threshold.csv
"""
import argparse
import csv
import json
import random
import sqlite3
from pathlib import Path

from src.data.split import dedupe, remove_leaks
from src.data.text import clean_text, reject_reason
from src.data import scales as scales_mod

SEED = 42
COLUMNS = ["id", "source_text", "target_text", "aligned"]
BANDS = {"low": (0.65, 0.75), "high": (0.75, 0.85)}  # low is [lo, hi), high is [lo, hi]
N = 100
# Second sheet: name -> (corpus_source, lowest score, score below, pairs). Samanantar was mined with
# LaBSE >= 0.80, so our score cannot tell its good and bad pairs apart near that value.
RECHECK = {"samanantar_85_90": ("samanantar", 0.85, 0.90, 40),
           "samanantar_90_up": ("samanantar", 0.90, 1.01, 40),
           "massive_75_up": ("bpcc_massive", 0.75, 1.01, 20)}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_sheet(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists and may hold marks; move it away first")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r["id"], r["source_text"], r["target_text"], ""])


def make_threshold_sheet(scale: str, out: Path, bands: dict | None = None, n: int = N) -> dict:
    """Sample n pairs per band from the scored pool (deduped, leak-free); write sheet and private key."""
    bands = bands or BANDS
    out = Path(out)
    cfg = scales_mod.SCALES[scale]
    pool = _read_jsonl(out / "processed" / "pool_scored.jsonl")
    stats: dict = {}
    pool = dedupe(pool, stats)
    pool = remove_leaks(pool, scales_mod_banned(cfg), stats)
    rng = random.Random(SEED)
    (lo_a, hi_a), (lo_b, hi_b) = bands["low"], bands["high"]
    avail = {"low": [r for r in pool if lo_a <= r["align_score"] < hi_a],
             "high": [r for r in pool if lo_b <= r["align_score"] <= hi_b]}
    picked, key = [], {}
    for band in ("low", "high"):
        cand = sorted(avail[band], key=lambda r: r["id"])
        sel = rng.sample(cand, min(n, len(cand)))
        for r in sel:
            key[r["id"]] = {"band": band, "score": r["align_score"]}
        picked += sel
    rng.shuffle(picked)
    _write_sheet(out / "checks" / "threshold.csv", picked)
    (out / "checks" / "threshold_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {"available": {b: len(v) for b, v in avail.items()}, "sampled": {b: sum(1 for k in key.values() if k["band"] == b) for b in avail}}


def make_recheck_sheet(scale: str, out: Path, groups: dict | None = None) -> dict:
    """checks/recheck.csv and its private key. Text is cleaned as in the build."""
    out = Path(out)
    sheet = out / "checks" / "recheck.csv"
    pool = []
    for r in _read_jsonl(out / "processed" / "pool_scored.jsonl"):
        r = {**r, "source_text": clean_text(r["source_text"]), "target_text": clean_text(r["target_text"])}
        if reject_reason(r["source_text"], r["target_text"]) is None:
            pool.append(r)
    stats: dict = {}
    pool = remove_leaks(dedupe(pool, stats), scales_mod_banned(scales_mod.SCALES[scale]), stats)
    rng = random.Random(SEED)
    picked, key, available = [], {}, {}
    for name, (source, low, high, n) in (groups or RECHECK).items():
        cand = sorted((r for r in pool if r["corpus_source"] == source and low <= r["align_score"] < high),
                      key=lambda r: r["id"])
        available[name] = len(cand)
        for r in rng.sample(cand, min(n, len(cand))):
            key[r["id"]] = {"band": name, "score": r["align_score"]}
            picked.append(r)
    rng.shuffle(picked)
    _write_sheet(sheet, picked)
    (out / "checks" / "recheck_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return {"available": available, "sampled": len(picked)}


def scales_mod_banned(cfg: dict) -> set[str]:
    from src.data.sources import load_eval_texts
    return load_eval_texts(cfg["root"])


def make_ac5_sheets(out: Path, n: int = N) -> dict:
    out = Path(out)
    rng = random.Random(SEED)
    con = sqlite3.connect(out / "tm_store" / "tm.db")
    tm = [dict(zip(("id", "source_text", "target_text"), r)) for r in
          con.execute("SELECT id, source_text, target_text FROM translation_memory_entry ORDER BY id")]
    con.close()
    test = sorted(_read_jsonl(out / "processed" / "test.jsonl"), key=lambda r: r["id"])
    sizes = {}
    for name, rows in (("ac5_tm", tm), ("ac5_test", test)):
        sel = rng.sample(rows, min(n, len(rows)))
        _write_sheet(out / "checks" / f"{name}.csv", sel)
        sizes[name] = len(sel)
    return sizes


def count_sheet(csv_path: Path) -> dict:
    """Aligned yes/no/blank, per band when <sheet>_key.json beside it covers the ids, plus overall."""
    csv_path = Path(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    keyp = csv_path.with_name(f"{csv_path.stem}_key.json")
    if not keyp.exists():  # a renamed copy of the threshold sheet
        keyp = csv_path.with_name("threshold_key.json")
    key = json.loads(keyp.read_text(encoding="utf-8")) if keyp.exists() else {}

    def tally(rs: list[dict]) -> dict:
        t = {"yes": 0, "no": 0, "blank": 0}
        for r in rs:
            v = (r.get("aligned") or "").strip()
            t["yes" if v == "1" else "no" if v == "0" else "blank"] += 1
        return t

    out = {"overall": tally(rows)}
    if key and all(r["id"] in key for r in rows):
        for band in dict.fromkeys(k["band"] for k in key.values()):
            out[band] = tally([r for r in rows if key[r["id"]]["band"] == band])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", choices=sorted(scales_mod.SCALES))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--ac5", action="store_true")
    ap.add_argument("--recheck", action="store_true")
    ap.add_argument("--count", type=Path)
    a = ap.parse_args()
    if a.count:
        print(json.dumps(count_sheet(a.count), indent=1))
    elif a.ac5:
        print(json.dumps(make_ac5_sheets(a.out), indent=1))
    else:
        if not a.scale:
            ap.error("--scale is required")
        make = make_recheck_sheet if a.recheck else make_threshold_sheet
        print(json.dumps(make(a.scale, a.out), indent=1))


if __name__ == "__main__":
    main()
