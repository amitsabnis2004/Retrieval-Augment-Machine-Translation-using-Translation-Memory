"""Check a finished build (SPEC-002 AC-2, AC-3, AC-4 and the hashes and sizes of AC-6).

    python -m src.data.verify --scale review1
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # faiss and torch each ship an OpenMP runtime

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sqlite3  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from src.data import scales as scales_mod  # noqa: E402
from src.data.sources import load_eval_texts  # noqa: E402
from src.data.split import SPLIT_ORDER  # noqa: E402
from src.data.text import normalize  # noqa: E402
from src.tm_indexer.index import load_index, recall_at_k  # noqa: E402

RECALL_LIMIT, QUERIES, SEED = 0.95, 1000, 42
SAME_VECTOR = 0.99  # a stored 8-bit vector against its own sentence encoded again


def verify(scale: str, out: Path, encoder=None) -> dict:
    """Every number recomputed from the files on disk; `ok` holds one verdict per criterion."""
    out = Path(out)
    cfg = scales_mod.SCALES[scale]
    manifest = json.loads((out / "manifests" / f"{scale}.json").read_text(encoding="utf-8"))
    con = sqlite3.connect(out / "tm_store" / "tm.db")
    tm = [dict(zip(("vid", "source_text", "target_text", "corpus_source"), r)) for r in con.execute(
        "SELECT faiss_vector_id, source_text, target_text, corpus_source "
        "FROM translation_memory_entry ORDER BY faiss_vector_id")]
    con.close()
    splits = {"tm": tm}
    for name in SPLIT_ORDER:
        if name != "tm":
            text = (out / "processed" / f"{name}.jsonl").read_text(encoding="utf-8")
            splits[name] = [json.loads(line) for line in text.split("\n") if line.strip()]

    banned = load_eval_texts(cfg["root"])
    texts = {n: {normalize(r[k]) for r in rows for k in ("source_text", "target_text")}
             for n, rows in splits.items()}
    names = list(splits)
    overlaps = {f"{a}/{b}": len(texts[a] & texts[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    overlaps.update({f"{n}/evaluation sets": len(texts[n] & banned) for n in names})

    if encoder is None:
        from src.embeddings.labse import EmbeddingService

        encoder = EmbeddingService(batch_size=32)
    vectors = np.asarray(encoder.encode([r["source_text"] for r in tm]), dtype=np.float32)
    index = load_index(out / "tm_store" / "tm.index")
    ids_ok = [r["vid"] for r in tm] == list(range(index.ntotal))
    if ids_ok:
        stored = index.reconstruct_n(0, index.ntotal)
        cosine = (stored * vectors).sum(1) / np.linalg.norm(stored, axis=1) / np.linalg.norm(vectors, axis=1)
        lowest = float(cosine.min())
    else:
        lowest = float("nan")
    val = splits["val"]
    queries = random.Random(SEED).sample(val, min(QUERIES, len(val)))
    recall = recall_at_k(index, vectors, np.asarray(encoder.encode([r["source_text"] for r in queries]),
                                                    dtype=np.float32))

    changed = [f for f, h in manifest["hashes"].items() if not f.endswith(":content")
               and hashlib.sha256((out / f).read_bytes()).hexdigest() != h]
    sizes = {n: len(splits[n]) for n in SPLIT_ORDER}
    return {
        "ok": {"AC-2": not any(overlaps.values()), "AC-3": ids_ok and lowest >= SAME_VECTOR,
               "AC-4": recall >= RECALL_LIMIT,
               "AC-6 hashes and sizes": not changed and sizes == manifest["split_sizes"]},
        "sizes": sizes, "shortfall": manifest["shortfall"],
        "by_source": {n: dict(sorted(Counter(r["corpus_source"] for r in rows).items()))
                      for n, rows in splits.items()},
        "overlaps": {k: v for k, v in overlaps.items() if v}, "pairs_of_sets_checked": len(overlaps),
        "evaluation_texts": len(banned), "index_vectors": index.ntotal, "lowest_own_vector_cosine": lowest,
        "recall_at_10": recall, "queries": len(queries), "efSearch": index.hnsw.efSearch, "changed_files": changed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", required=True, choices=sorted(scales_mod.SCALES))
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    result = verify(a.scale, a.out)
    print(json.dumps(result, indent=1))
    raise SystemExit(0 if all(result["ok"].values()) else 1)


if __name__ == "__main__":
    main()
