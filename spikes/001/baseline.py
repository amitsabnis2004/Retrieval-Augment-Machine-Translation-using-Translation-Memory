"""SPEC-001 Task 4 (AC-2): untuned baseline on the 200 held-out pairs."""
import csv
import json
import time
from pathlib import Path

from common import MODEL_NAME, SEED, chrfpp, load, translate

OUT = Path(__file__).resolve().parent / "out"
YES, NO = {"1", "y", "yes", "true"}, {"0", "n", "no", "false"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_marks(path):
    """id -> True (useful) / False (not useful) for the hand-marked rows."""
    marks = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            v = r["ok"].strip().lower()
            if v in YES:
                marks[r["id"]] = True
            elif v in NO:
                marks[r["id"]] = False
    return marks


def subset_scores(rows, hyps, marks):
    out = {}
    for name, want in (("marked_useful", True), ("marked_not_useful", False)):
        idx = [i for i, r in enumerate(rows) if marks.get(r["id"]) is want]
        out[name] = {"n": len(idx),
                     "chrfpp": chrfpp([hyps[i] for i in idx], [rows[i]["ref"] for i in idx]) if idx else None}
    return out


def main():
    t0 = time.time()
    rows = read_jsonl(OUT / "heldout.jsonl")
    model, tok, ip = load()
    hyps = translate(model, tok, ip, [r["src"] for r in rows])
    with (OUT / "baseline.jsonl").open("w", encoding="utf-8") as f:
        for r, h in zip(rows, hyps):
            f.write(json.dumps({"id": r["id"], "src": r["src"], "ref": r["ref"], "hyp": h}, ensure_ascii=False) + "\n")
    summary = {
        "model": MODEL_NAME, "seed": SEED, "num_beams": 5, "max_length": 256,
        "rows": len(rows), "chrfpp": chrfpp(hyps, [r["ref"] for r in rows]),
        "subsets": subset_scores(rows, hyps, read_marks(OUT / "heldout_check.csv")),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (OUT / "baseline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
