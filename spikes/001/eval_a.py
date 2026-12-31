"""SPEC-001 Task 5 (AC-3): score the option A adapter on the 200 held-out rows."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "D:\\hf-cache")

from baseline import read_jsonl, read_marks, subset_scores
from common import MODEL_NAME, SEED, bootstrap_diff, chrfpp
from option_a import SEP, build_source, pair_examples, translate_a

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MODES = ("close", "random", "none")


def count_not_fitting(rows, mode, ip, ex_ip, tok):
    """Rows that had a non-empty example but whose source came back as the baseline."""
    pairs = pair_examples(rows, mode, SEED)
    n = 0
    for r, (es, et) in zip(rows, pairs):
        if not (es or "").strip() or not (et or "").strip():
            continue
        if f" {SEP} " not in build_source(r["src"], es, et, ip, tok, ex_ip=ex_ip):
            n += 1
    return n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    from IndicTransToolkit import IndicProcessor
    from peft import PeftModel

    from common import load

    rows = read_jsonl(OUT / "heldout.jsonl")
    model, tok, ip = load()
    model = PeftModel.from_pretrained(model, OUT / "A").eval()
    ex_ip = IndicProcessor(inference=False)
    refs = [r["ref"] for r in rows]
    marks = read_marks(OUT / "heldout_check.csv")

    hyps, summary = {}, {"model": MODEL_NAME, "seed": SEED, "rows": len(rows), "chrfpp": {}, "subsets": {}}
    for mode in MODES:
        hyps[mode] = translate_a(model, tok, ip, ex_ip, rows, mode)
        with (OUT / f"A_eval_{mode}.jsonl").open("w", encoding="utf-8") as f:
            for r, h in zip(rows, hyps[mode]):
                f.write(json.dumps({"id": r["id"], "src": r["src"], "ref": r["ref"], "hyp": h}, ensure_ascii=False) + "\n")
        summary["chrfpp"][mode] = chrfpp(hyps[mode], refs)
        summary["subsets"][mode] = subset_scores(rows, hyps[mode], marks)
        print(mode, summary["chrfpp"][mode], flush=True)
    for other in ("random", "none"):
        d, lo, hi = bootstrap_diff(hyps["close"], hyps[other], refs, n=1000, seed=SEED)
        summary[f"bootstrap_close_minus_{other}"] = {"diff": d, "ci95_low": lo, "ci95_high": hi}
    base = json.loads((OUT / "baseline_summary.json").read_text(encoding="utf-8"))
    summary["untuned_baseline_chrfpp"] = base["chrfpp"]
    summary["untuned_baseline_subsets"] = base["subsets"]
    summary["close_rows_no_example_did_not_fit"] = count_not_fitting(rows, "close", ip, ex_ip, tok)
    (OUT / "A_eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
