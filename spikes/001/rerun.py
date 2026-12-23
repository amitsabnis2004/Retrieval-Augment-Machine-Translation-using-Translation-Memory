"""SPEC-001 Task 5: the one corrected rerun of option A (change log, 2026-12-10).

Stages: data, train, eval. A finished stage is skipped. Outputs go to out/rerun/;
the first-run files in out/ are only read.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "D:\\hf-cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from common import SEED  # noqa: E402
from data import (  # noqa: E402
    HELD_CAND, HELD_MIN, HELD_N, LABSE, assert_disjoint, build_pairs, make_rows,
    normalize, pick_heldout, retrieve, write_jsonl,
)
from src.data.text import clean_quotes, reject_reason  # noqa: E402

OUT = HERE / "out"
RERUN = OUT / "rerun"
TEXT_FIELDS = ("src", "ref", "tgt", "ex_src", "ex_tgt")
NEW_HELD, TRAIN_N, TRAIN_CAND = 400, 5_000, 20_000
LABSE_BATCH, TRANSLATE_BATCH = 32, 8
MODES = ("untuned", "none", "random", "close")


def clean_fields(row):
    return {k: clean_quotes(v) if k in TEXT_FIELDS else v for k, v in row.items()}


def seen_keys(rows):
    """Normalized English and Kannada of the given rows."""
    seen = set()
    for r in rows:
        seen.add(normalize(r["src"]))
        seen.add(normalize(r.get("tgt", r.get("ref", ""))))
    return seen


def overlaps(row, seen):
    return normalize(row["src"]) in seen or normalize(row["ref"]) in seen


def pick_new_heldout(rows, old_ids, seen, min_score, n, seed):
    ok = [r for r in rows if r["score"] >= min_score and r["id"] not in old_ids and not overlaps(r, seen)]
    return sorted(random.Random(seed).sample(ok, n), key=lambda r: r["id"])


def pick_training(rows, seen, min_score, n):
    """First n usable rows in stream order, cleaned."""
    picked = []
    stats = {"read": 0, "below_score": 0, "quote_mismatch": 0, "overlap": 0}
    for r in rows:
        if len(picked) >= n:
            break
        stats["read"] += 1
        if r["score"] < min_score:
            stats["below_score"] += 1
        elif "quote_mismatch" in (reject_reason(r["src"], r["ref"]), reject_reason(r["ex_src"], r["ex_tgt"])):
            stats["quote_mismatch"] += 1
        elif overlaps(r, seen):
            stats["overlap"] += 1
        else:
            picked.append(clean_fields(r))
    return picked, stats


def count_leading_quotes(hyps):
    return sum(h.startswith('"') for h in hyps)


def lower_priority():
    import ctypes
    from ctypes import wintypes

    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    if not k.SetPriorityClass(k.GetCurrentProcess(), 0x4000):  # BELOW_NORMAL
        raise OSError("could not lower process priority")
    print("process priority: below normal")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def data_stage():
    if (RERUN / "manifest.json").exists():
        print("data: done, skipping")
        return
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    stats = {}
    pool_raw, _old_train, extra, _dev = build_pairs(stats, extra=HELD_CAND + TRAIN_CAND)
    held_cand, train_cand = extra[:HELD_CAND], extra[HELD_CAND:]
    model = SentenceTransformer(LABSE, device="cuda")

    def enc(texts):
        return model.encode(texts, normalize_embeddings=True, batch_size=LABSE_BATCH,
                            show_progress_bar=False).astype("float32")

    def search(vecs, cands, pool, prefix):
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        src, ref = [c["src"] for c in cands], [c["tgt"] for c in cands]
        return make_rows(prefix, src, ref, pool, retrieve(enc(src), src, ref, index, pool))[0]

    # Held-out candidates are retrieved on the text as streamed, so the 1,854
    # qualifying rows and their examples are the first run's.
    raw_vecs = enc([p["src"] for p in pool_raw])
    rows = search(raw_vecs, held_cand, pool_raw, "sh")
    qualifying = sum(r["score"] >= HELD_MIN for r in rows)
    old = read_jsonl(OUT / "heldout.jsonl")
    again = pick_heldout(rows, HELD_MIN, HELD_N, SEED)
    key = lambda r: (r["id"], r["src"], r["ref"], r["ex_src"], r["ex_tgt"])  # noqa: E731
    if qualifying != 1854 or [key(r) for r in again] != [key(r) for r in old]:
        raise RuntimeError(f"first-run held-out not reproduced (qualifying={qualifying})")

    # Training is retrieved from the cleaned pool; only changed rows are re-embedded.
    pool = [clean_fields(p) for p in pool_raw]
    changed = [i for i, (a, b) in enumerate(zip(pool, pool_raw)) if a["src"] != b["src"]]
    vecs = np.array(raw_vecs)
    if changed:
        vecs[changed] = enc([pool[i]["src"] for i in changed])

    old_ids = {r["id"] for r in old}
    pool_keys = seen_keys(pool)
    new = pick_new_heldout(rows, old_ids, pool_keys, HELD_MIN, NEW_HELD, SEED)
    held = [clean_fields(r) for r in old + new]
    held_keys = seen_keys(held)

    cleaned_cand = [clean_fields(c) for c in train_cand]
    cand_rows = search(vecs, cleaned_cand, pool, "tn")
    train, tstats = pick_training(cand_rows, pool_keys | held_keys, HELD_MIN, TRAIN_N)
    if len(train) != TRAIN_N:
        raise RuntimeError(f"only {len(train)} training rows: {tstats}")
    assert_disjoint(held, pool)
    assert_disjoint(held, train)
    assert_disjoint(train, pool)
    assert_disjoint(train, held)

    write_jsonl(RERUN / "train.jsonl", train)
    write_jsonl(RERUN / "heldout.jsonl", held)
    used = train_cand[: tstats["read"]]
    manifest = {
        "seed": SEED, "pool": len(pool), "pool_src_changed_by_cleaning": len(changed),
        "stream_filter": stats["filter_counts"], "heldout_candidates": len(held_cand),
        "heldout_qualifying": qualifying, "heldout_old": len(old), "heldout_new": len(new),
        "heldout_remaining_excluded_pool_overlap": sum(
            r["score"] >= HELD_MIN and r["id"] not in old_ids and overlaps(r, pool_keys) for r in rows),
        "heldout_rows_changed_by_cleaning": sum(clean_fields(r) != r for r in old + new),
        "train_rows": len(train), "train_candidates": tstats,
        "train_read_with_quote_change": sum(clean_fields(c) != c for c in used),
        "train_rows_one_sided_quote_kept_other_reason": sum(
            ('"' in r["src"]) != ('"' in r["ref"]) or ('"' in r["ex_src"]) != ('"' in r["ex_tgt"]) for r in train),
        "labse_batch": LABSE_BATCH, "seconds": round(time.time() - t0, 1),
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    write_json(RERUN / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def train_stage():
    out = RERUN / "A"
    if (out / "adapter_model.safetensors").exists() and (out / "log.jsonl").exists():
        print("train: done, skipping")
        return
    import train

    t0 = time.time()
    train.OUT = RERUN
    sys.argv = ["train.py", "--option", "A", "--n", "5000", "--epochs", "3", "--lr", "2e-4",
                "--lora-dropout", "0.05", "--out", "out/rerun/A"]
    train.main()
    print(f"train stage: {time.time() - t0:.0f}s")


def eval_stage():
    import torch
    from IndicTransToolkit import IndicProcessor
    from peft import PeftModel
    from sacrebleu.metrics import CHRF

    from baseline import read_marks, subset_scores
    from common import MODEL_NAME, bootstrap_diff, chrfpp, load, translate
    from option_a import translate_a

    t0 = time.time()
    rows = read_jsonl(RERUN / "heldout.jsonl")
    refs = [r["ref"] for r in rows]
    path = {m: RERUN / f"eval_{m}.jsonl" for m in MODES}
    hyps = {m: [x["hyp"] for x in read_jsonl(p)] for m, p in path.items() if p.exists()}
    hyps = {m: h for m, h in hyps.items() if len(h) == len(rows)}

    def save(mode, out):
        hyps[mode] = out
        write_jsonl(path[mode], [{"id": r["id"], "src": r["src"], "ref": r["ref"], "hyp": h}
                                 for r, h in zip(rows, out)])
        print(mode, chrfpp(out, refs), flush=True)

    if len(hyps) < len(MODES):
        model, tok, ip = load()
        if "untuned" not in hyps:  # before the adapter is attached to the model
            save("untuned", translate(model, tok, ip, [r["src"] for r in rows], batch_size=TRANSLATE_BATCH))
        model = PeftModel.from_pretrained(model, RERUN / "A").eval()
        ex_ip = IndicProcessor(inference=False)
        for mode in ("none", "random", "close"):
            if mode not in hyps:
                save(mode, translate_a(model, tok, ip, ex_ip, rows, mode, batch_size=TRANSLATE_BATCH, seed=SEED))

    marks = read_marks(OUT / "heldout_check.csv")
    old_ids = {r["id"] for r in read_jsonl(OUT / "heldout.jsonl")}
    splits = {"old_200": [i for i, r in enumerate(rows) if r["id"] in old_ids],
              "new_400": [i for i, r in enumerate(rows) if r["id"] not in old_ids]}
    summary = {
        "model": MODEL_NAME, "seed": SEED, "rows": len(rows), "translate_batch": TRANSLATE_BATCH,
        "chrfpp": {m: chrfpp(hyps[m], refs) for m in MODES},
        "marked_subsets": {m: subset_scores(rows, hyps[m], marks) for m in MODES},
        "splits": {name: {"n": len(idx), **{m: chrfpp([hyps[m][i] for i in idx], [refs[i] for i in idx])
                                              for m in MODES}} for name, idx in splits.items()},
        "outputs_starting_with_quote": {m: count_leading_quotes(hyps[m]) for m in MODES},
        "refs_starting_with_quote": count_leading_quotes(refs),
    }
    for other in ("random", "none", "untuned"):
        d, lo, hi = bootstrap_diff(hyps["close"], hyps[other], refs, n=1000, seed=SEED)
        summary[f"bootstrap_close_minus_{other}"] = {"diff": d, "ci95_low": lo, "ci95_high": hi}
    summary["result"] = "PASS" if summary["bootstrap_close_minus_random"]["ci95_low"] > 0 else "FAIL"
    summary["eval_seconds"] = round(time.time() - t0, 1)
    summary["eval_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    write_json(RERUN / "summary.json", summary)

    chrf = CHRF(word_order=2, eps_smoothing=True)
    per_row = []
    for i, r in enumerate(rows):
        rec = dict(r, hyp={m: hyps[m][i] for m in MODES},
                   chrfpp={m: chrf.sentence_score(hyps[m][i], [refs[i]]).score for m in MODES})
        rec["close_minus_none"] = rec["chrfpp"]["close"] - rec["chrfpp"]["none"]
        per_row.append(rec)
    write_jsonl(RERUN / "per_row.jsonl", per_row)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    ranked = sorted(per_row, key=lambda r: r["close_minus_none"])
    for title, group in (("BEST", ranked[::-1][:3]), ("WORST", ranked[:3])):
        for r in group:
            print(title, json.dumps({"id": r["id"], "delta": round(r["close_minus_none"], 1), "src": r["src"],
                                     "ref": r["ref"], "ex_src": r["ex_src"], "ex_tgt": r["ex_tgt"],
                                     "none": r["hyp"]["none"], "close": r["hyp"]["close"]}, ensure_ascii=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    stage = sys.argv[1]
    run = {"data": data_stage, "train": train_stage, "eval": eval_stage}[stage]
    lower_priority()
    RERUN.mkdir(parents=True, exist_ok=True)
    run()


if __name__ == "__main__":
    main()
