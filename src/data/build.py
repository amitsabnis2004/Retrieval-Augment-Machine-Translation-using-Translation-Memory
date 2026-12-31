"""One command: sources -> filters -> alignment -> dedupe -> leak removal -> splits -> TM database -> FAISS index -> manifest.

    python -m src.data.build --scale fixture|review1|review2 [--out data]
"""
import os

# faiss-cpu ships LLVM OpenMP (libomp140) and torch ships Intel OpenMP (libiomp5md). Whichever
# initializes second aborts the process ("OMP: Error #15") unless this is set. sentence-transformers
# already sets it in-process (via sklearn), but only after torch has initialized, so the build would
# depend on import and call order. Set it here, before faiss or torch load. faiss runs single-threaded
# below, so the two runtimes never compete.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import unicodedata  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from importlib import metadata  # noqa: E402
from itertools import chain  # noqa: E402
from pathlib import Path  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402

from src.data import scales as scales_mod  # noqa: E402
from src.data.align import align_scores  # noqa: E402
from src.data.sources import load_bpcc, load_eval_texts, load_samanantar  # noqa: E402
from src.data.split import SPLIT_ORDER, dedupe, remove_leaks, split  # noqa: E402
from src.data.text import clean_text, normalize, pair_id, reject_reason  # noqa: E402
from src.tm_indexer.index import build_index, save_index, set_ef  # noqa: E402
from src.tm_indexer.store import TranslationMemoryRepository  # noqa: E402

SEED = 42
EF_SEARCH = 128
IN22_MESSAGE = (
    "Cannot load the IN22 evaluation sets, which AC-2 needs to keep TM and training data disjoint from them. "
    "Accept the terms on https://huggingface.co/datasets/ai4bharat/IN22-Gen and "
    "https://huggingface.co/datasets/ai4bharat/IN22-Conv with the account whose token is in .env (HF_TOKEN), then rerun."
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["id"])
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _counts(rows: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r["corpus_source"]] = out.get(r["corpus_source"], 0) + 1
    return {"all": len(rows), **dict(sorted(out.items()))}


def _versions() -> dict[str, str]:
    out = {}
    for lib in ("transformers", "sentence-transformers", "faiss-cpu", "datasets"):
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = "unknown"
    out["faiss"] = faiss.__version__
    return out


def _load(cfg: dict, stats: dict) -> list[dict]:
    root = cfg["root"]
    streams = [load_bpcc(p, root, stats) for p in cfg["bpcc_parts"]]
    if cfg["samanantar"]:
        streams.append(load_samanantar(cfg["samanantar"], root))
    return list(chain(*streams))


def apply_cutoffs(rows: list[dict], align: dict) -> list[dict]:
    """Rows at or above the cutoff of their corpus_source; a source with cutoff None is dropped."""
    def cutoff(source: str) -> float | None:
        return align.get(source, align["default"])

    return [r for r in rows if cutoff(r["corpus_source"]) is not None
            and r["align_score"] >= cutoff(r["corpus_source"])]


# --light: smaller GPU batches, short rests, and saved progress so a crash loses at most one chunk.
LIGHT_BATCH, LIGHT_CHUNK, LIGHT_PAUSE = 32, 5_000, 2.0


def build(scale: str, out: Path, encoder=None, stop_after: str | None = None, light: bool = False) -> dict:
    cfg = scales_mod.SCALES[scale]
    out = Path(out)
    sizes = cfg["sizes"]
    undecided = [s for s, v in cfg["align"].items() if v == scales_mod.UNDECIDED]
    if undecided and stop_after != "align":
        raise ValueError(f"No alignment cutoff decided for: {', '.join(undecided)} (SPEC-002 section 4). "
                         "Set it in src/data/scales.py after the hand check.")
    stats: dict = {}
    rejected: dict[str, int] = {}
    rejected_by_source: dict[str, dict[str, int]] = {}
    counts: dict[str, dict] = {}

    rows = _load(cfg, stats)
    counts["loaded"] = _counts(rows)

    kept, nfc_changed = [], 0
    for r in rows:
        nfc_changed += not all(unicodedata.is_normalized("NFC", r[k] or "") for k in ("source_text", "target_text"))
        r["source_text"], r["target_text"] = clean_text(r["source_text"]), clean_text(r["target_text"])
        reason = reject_reason(r["source_text"], r["target_text"])
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            by_src = rejected_by_source.setdefault(r["corpus_source"], {})
            by_src[reason] = by_src.get(reason, 0) + 1
        else:
            kept.append(r)
    counts["after_reject"] = _counts(kept)

    if encoder is None:
        from src.embeddings.labse import EmbeddingService

        encoder = EmbeddingService(batch_size=LIGHT_BATCH) if light else EmbeddingService()
    if light:
        scores = align_scores(kept, encoder, chunk=LIGHT_CHUNK, checkpoint=out / "processed" / "align_parts",
                              pause=LIGHT_PAUSE)
    else:
        scores = align_scores(kept, encoder)
    pool = [{"id": pair_id(r["source_text"]), "source_text": r["source_text"], "target_text": r["target_text"],
             "domain": "general", "corpus_source": r["corpus_source"], "align_score": float(s)}
            for r, s in zip(kept, scores)]
    manifest = {"scale": scale, "seed": SEED, "created_at": datetime.now(timezone.utc).isoformat(),
                "sources": {s: scales_mod.SOURCES[s] for s in sorted({r["corpus_source"] for r in rows})},
                "thresholds": {"align": cfg["align"], "align_strict": cfg["align_strict"]},
                "bad_rows": stats.get("bad_rows", 0), "nfc_changed": nfc_changed, "rejected": dict(sorted(rejected.items())),
                "rejected_by_source": {s: dict(sorted(v.items())) for s, v in sorted(rejected_by_source.items())},
                "counts": counts, "dropped": {}, "versions": _versions()}
    if stop_after == "align":
        _write_jsonl(out / "processed" / "pool_scored.jsonl", pool)
        return manifest

    pool = apply_cutoffs(pool, cfg["align"])
    counts["after_align"] = _counts(pool)
    pool = dedupe(pool, stats)
    manifest["dropped"]["dedupe"] = stats["dedupe_dropped"]
    counts["after_dedupe"] = _counts(pool)

    try:
        banned = load_eval_texts(cfg["root"])
    except Exception as e:
        if cfg["root"] is None:
            # Also reached by a FLORES download error or an IN22 column change: show the cause.
            raise RuntimeError(f"{IN22_MESSAGE} Cause: {type(e).__name__}: {e}") from e
        raise
    pool = remove_leaks(pool, banned, stats)
    manifest["dropped"]["leaks"] = stats["leaks_dropped"]
    counts["after_leaks"] = _counts(pool)

    splits, shortfall = split(pool, sizes, SEED, strict={"val": cfg["align_strict"], "test": cfg["align_strict"]})
    manifest["split_sizes"] = {n: len(splits[n]) for n in SPLIT_ORDER}
    manifest["shortfall"] = shortfall
    manifest["unused_rows"] = len(pool) - sum(len(v) for v in splits.values())

    files = []
    for name in SPLIT_ORDER:
        if name != "tm":
            _write_jsonl(out / "processed" / f"{name}.jsonl", splits[name])
            files.append(f"processed/{name}.jsonl")

    tm_rows = sorted(splits["tm"], key=lambda r: r["id"])
    db_path = out / "tm_store" / "tm.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    repo = TranslationMemoryRepository(db_path)
    repo.create()
    repo.add(tm_rows)
    vectors = encoder.encode([r["source_text"] for r in tm_rows])
    faiss.omp_set_num_threads(1)  # multi-threaded HNSW insertion is not deterministic
    index = build_index(np.asarray(vectors, dtype=np.float32))
    set_ef(index, EF_SEARCH)
    save_index(index, out / "tm_store" / "tm.index")
    files += ["tm_store/tm.db", "tm_store/tm.index"]
    manifest["efSearch"] = EF_SEARCH

    hashes = {f: _sha256(out / f) for f in files}
    # tm.db embeds created_at, so its file hash changes per build; this hash covers its rows only.
    content = hashlib.sha256(json.dumps([(r["id"], i, r["source_text"], r["target_text"])
                                         for i, r in enumerate(tm_rows)], ensure_ascii=False).encode("utf-8"))
    hashes["tm_store/tm.db:content"] = content.hexdigest()
    manifest["hashes"] = hashes
    mpath = out / "manifests" / f"{scale}.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", required=True, choices=sorted(scales_mod.SCALES))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--stop-after", choices=["align"], default=None)
    ap.add_argument("--light", action="store_true", help="lower GPU load and resumable alignment")
    a = ap.parse_args()
    m = build(a.scale, a.out, stop_after=a.stop_after, light=a.light)
    if a.stop_after:
        keys = ("scale", "bad_rows", "rejected", "rejected_by_source", "counts")
    else:
        keys = ("scale", "split_sizes", "shortfall", "unused_rows")
    print(json.dumps({k: m[k] for k in keys}, indent=1))


if __name__ == "__main__":
    main()
