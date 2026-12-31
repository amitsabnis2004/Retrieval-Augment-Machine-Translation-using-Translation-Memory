"""SPEC-001 Task 3: example pool, training rows and held-out candidates."""
import csv
import json
import random
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

from common import SEED

OUT = Path(__file__).resolve().parent / "out"
FLORES = OUT / "flores" / "flores200_dataset"
LABSE = "sentence-transformers/LaBSE"
POOL_N, TRAIN_N = 50_000, 5_000
HELD_CAND, HELD_N, HELD_MIN, CHECK_N = 5_000, 200, 0.75, 50


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())


def retrieve(query_vecs, query_src, query_ref, index, pool, k=10):
    """Best neighbour per query whose normalized English and Kannada both differ
    from the query's English and reference. pool items are dicts with 'src' and 'tgt'.
    Returns one (pool_idx, score) per query, or None if no candidate qualifies."""
    scores, ids = index.search(np.ascontiguousarray(query_vecs, dtype="float32"), k)
    results = []
    for q in range(len(query_src)):
        qs, qr = normalize(query_src[q]), normalize(query_ref[q])
        best = None
        for idx, sc in zip(ids[q], scores[q]):
            if idx < 0:
                continue
            if normalize(pool[idx]["src"]) != qs and normalize(pool[idx]["tgt"]) != qr:
                best = (int(idx), float(sc))
                break
        results.append(best)
    return results


def read_lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def flores_sets():
    d = FLORES
    dev = list(zip(read_lines(d / "dev/eng_Latn.dev"), read_lines(d / "dev/kan_Knda.dev")))
    test = list(zip(read_lines(d / "devtest/eng_Latn.devtest"), read_lines(d / "devtest/kan_Knda.devtest")))
    return dev, test


def load_samanantar():
    import os
    from datasets import load_dataset

    def go(token=None):
        kw = {"token": token} if token else {}
        ds = load_dataset("ai4bharat/samanantar", "kn", split="train", streaming=True, **kw)
        return iter(ds)

    try:
        it = go()
        first = next(it)
        return first, it
    except Exception:
        token = None
        for line in (Path(__file__).resolve().parents[2] / ".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN"):
                token = line.split("=", 1)[1].strip().strip("\"'")
        it = go(token)
        return next(it), it


def build_pairs(stats, extra=0):
    dev, test = flores_sets()
    banned = set()
    for en, kn in dev + test:
        banned.add(normalize(en))
        banned.add(normalize(kn))
    stats["flores_dev_lines"], stats["flores_devtest_lines"] = len(dev), len(test)
    first, it = load_samanantar()
    seen_pair, seen_en = set(), set()
    kept = []
    c = dict(streamed=0, empty=0, flores_leak=0, duplicate=0)

    def rows():
        yield first
        yield from it

    for r in rows():
        c["streamed"] += 1
        en, kn = (r.get("src") or "").strip(), (r.get("tgt") or "").strip()
        ne, nk = normalize(en), normalize(kn)
        if not ne or not nk:
            c["empty"] += 1
            continue
        if ne in banned or nk in banned:
            c["flores_leak"] += 1
            continue
        # duplicate pairs, plus repeated English so pool and train share none
        if (ne, nk) in seen_pair or ne in seen_en:
            c["duplicate"] += 1
            continue
        seen_pair.add((ne, nk))
        seen_en.add(ne)
        kept.append({"src": en, "tgt": kn})
        if len(kept) >= POOL_N + TRAIN_N + extra:
            break
    stats["filter_counts"] = c
    stats["kept"] = len(kept)
    return kept[:POOL_N], kept[POOL_N:POOL_N + TRAIN_N], kept[POOL_N + TRAIN_N:], dev


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_rows(prefix, srcs, refs, pool, res):
    rows, dropped = [], 0
    for i, (s, r, hit) in enumerate(zip(srcs, refs, res)):
        if hit is None:
            dropped += 1
            continue
        idx, sc = hit
        rows.append({"id": f"{prefix}{i}", "src": s, "ref": r,
                     "ex_src": pool[idx]["src"], "ex_tgt": pool[idx]["tgt"], "score": sc})
    return rows, dropped


def build():
    import faiss
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"seed": SEED, "labse_model": LABSE}
    pool, train, _extra, dev = build_pairs(stats, extra=0)
    stats["pool_size"], stats["train_pairs"] = len(pool), len(train)
    assert not ({normalize(p["src"]) for p in pool} & {normalize(t["src"]) for t in train})
    model = SentenceTransformer(LABSE, device="cuda")

    def enc(texts):
        return model.encode(texts, normalize_embeddings=True, batch_size=256,
                            show_progress_bar=False).astype("float32")

    pool_vecs = enc([p["src"] for p in pool])
    index = faiss.IndexFlatIP(pool_vecs.shape[1])
    index.add(pool_vecs)

    tr_src, tr_ref = [t["src"] for t in train], [t["tgt"] for t in train]
    train_rows, d1 = make_rows("tr", tr_src, tr_ref, pool, retrieve(enc(tr_src), tr_src, tr_ref, index, pool))
    dv_src, dv_ref = [d[0] for d in dev], [d[1] for d in dev]
    rev_rows, d2 = make_rows("fd", dv_src, dv_ref, pool, retrieve(enc(dv_src), dv_src, dv_ref, index, pool))
    rev_rows.sort(key=lambda r: -r["score"])

    write_jsonl(OUT / "train.jsonl", train_rows)
    write_jsonl(OUT / "review.jsonl", rev_rows)
    with (OUT / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "score", "src", "ex_src", "ok"])
        for r in rev_rows:
            w.writerow([r["id"], f"{r['score']:.4f}", r["src"], r["ex_src"], ""])

    sc = np.array([r["score"] for r in rev_rows])
    stats.update(
        train_rows=len(train_rows), train_dropped_no_neighbour=d1,
        review_rows=len(rev_rows), review_dropped_no_neighbour=d2,
        review_score={"min": float(sc.min()), "median": float(np.median(sc)), "max": float(sc.max()),
                      "ge_0.7": int((sc >= 0.7).sum()), "ge_0.8": int((sc >= 0.8).sum()),
                      "ge_0.9": int((sc >= 0.9).sum())},
        runtime_seconds=round(time.time() - t0, 1),
    )
    (OUT / "data_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def pick_heldout(rows, min_score, n, seed):
    ok = [r for r in rows if r["score"] >= min_score]
    if len(ok) <= n:
        return sorted(ok, key=lambda r: r["id"])
    return sorted(random.Random(seed).sample(ok, n), key=lambda r: r["id"])


def assert_disjoint(heldout, others):
    seen = set()
    for o in others:
        seen.add(normalize(o["src"]))
        seen.add(normalize(o.get("tgt", o.get("ref", ""))))
    for h in heldout:
        if normalize(h["src"]) in seen or normalize(h["ref"]) in seen:
            raise ValueError(f"held-out row {h.get('id')} overlaps the other set")


def heldout():
    import faiss
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    stats = {}
    pool, train, extra, _dev = build_pairs(stats, extra=HELD_CAND)
    old = [json.loads(line)["src"] for line in (OUT / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train_src = {t["src"] for t in train}
    if not all(s in train_src for s in old):
        raise RuntimeError("train.jsonl rows not found in rebuilt train pairs: the stream changed")
    model = SentenceTransformer(LABSE, device="cuda")

    def enc(texts):
        return model.encode(texts, normalize_embeddings=True, batch_size=256,
                            show_progress_bar=False).astype("float32")

    pool_vecs = enc([p["src"] for p in pool])
    index = faiss.IndexFlatIP(pool_vecs.shape[1])
    index.add(pool_vecs)
    c_src, c_ref = [e["src"] for e in extra], [e["tgt"] for e in extra]
    rows, dropped = make_rows("sh", c_src, c_ref, pool, retrieve(enc(c_src), c_src, c_ref, index, pool))
    held = pick_heldout(rows, HELD_MIN, HELD_N, SEED)
    assert_disjoint(held, pool)
    assert_disjoint(held, train)
    write_jsonl(OUT / "heldout.jsonl", held)
    with (OUT / "heldout_check.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "score", "src", "ex_src", "ex_tgt", "ok"])
        for r in random.Random(SEED).sample(held, min(CHECK_N, len(held))):
            w.writerow([r["id"], f"{r['score']:.4f}", r["src"], r["ex_src"], r["ex_tgt"], ""])
    sc = np.array([r["score"] for r in held]) if held else np.zeros(1)
    man = {
        "candidates": len(extra), "candidates_with_neighbour": len(rows),
        "qualifying": sum(r["score"] >= HELD_MIN for r in rows), "heldout_rows": len(held),
        "score": {"min": float(sc.min()), "median": float(np.median(sc)), "max": float(sc.max())},
        "ge_0.8": int((sc >= 0.8).sum()), "ge_0.9": int((sc >= 0.9).sum()),
        "runtime_seconds": round(time.time() - t0, 1), "seed": SEED,
    }
    (OUT / "heldout_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps(man, indent=2))


def check():
    yes, no = {"1", "y", "yes", "true"}, {"0", "n", "no", "false"}
    with (OUT / "heldout_check.csv").open(encoding="utf-8-sig", newline="") as f:
        oks = [r["ok"].strip().lower() for r in csv.DictReader(f)]
    ny, nn = sum(o in yes for o in oks), sum(o in no for o in oks)
    print(f"yes={ny} no={nn} blank={len(oks) - ny - nn}")
    print("PASS" if ny >= 40 else "FAIL")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"build": build, "heldout": heldout, "check": check}[cmd]()
