"""Retrieved examples for every split, and the training mix built from them (SPEC-005 Task 2).

    python -m src.models.examples --splits train gate_train gate_dev val [--device cuda]

writes `data/processed/examples/<split>.jsonl`: the split's fields plus `matches`. A sidecar
`<split>.meta.json` records the split file and translation memory it was made from, so a
resumed run cannot mix rows from two versions. Importing this module loads no torch or faiss.
"""
import os

# faiss and torch each ship an OpenMP runtime; see src/data/build.py. Set before either loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

from src.data.text import normalize  # noqa: E402

SEED = 42
SPLITS = ("train", "gate_train", "gate_dev", "val")  # never `test` (SPEC-005, Global Constraints)
TOP_K = 5
SAVE_EVERY = 500
# Lowest score of a training example, and retrieved rows per `random` row and per `none` row.
# Run lora-r1 used 0.65 and 8. 0.5 is the retriever's floor, so training sees the examples that
# translation will see (SPEC-005 change log).
CLOSE, PER_CONTROL = 0.5, 18
SHARES = (0.5, 0.65, 0.75, 0.85)
DRAWS = 20  # random examples tried on one row before it is passed over


def training_rows(rows: list[dict], builder, seed: int = SEED, close: float = CLOSE,
                  per_control: int = PER_CONTROL) -> list[dict]:
    """`retrieved`, `random` and `none` rows (90 / 5 / 5 by default), each with 0 or 1 matches."""
    rows = [r for r in rows if not builder.has_placeholder(r["source_text"])]

    def fits(row: dict, match: dict) -> bool:
        return bool(builder.build(row["source_text"], [match])[1])

    def as_row(row: dict, matches: list[dict], kind: str) -> dict:
        return {**row, "matches": matches, "kind": kind}

    retrieved, others = [], []
    for row in rows:
        first = row["matches"][:1]
        if first and first[0]["dense_score"] >= close and fits(row, first[0]):
            retrieved.append(as_row(row, first, "retrieved"))
        else:
            others.append(row)

    rng = random.Random(seed)
    rng.shuffle(others)
    wanted = round(len(retrieved) / per_control)
    donors = [r["matches"][0] for r in retrieved]
    drawn, passed = [], []
    remaining = iter(others)
    for row in remaining:
        if len(drawn) == wanted:
            passed.append(row)
            break
        own = {_pair(m) for m in row["matches"][:1]}
        for _ in range(DRAWS):
            match = rng.choice(donors)
            if _pair(match) not in own and fits(row, match):
                drawn.append(as_row(row, [match], "random"))
                break
        else:
            passed.append(row)
    none = [as_row(r, [], "none") for r in [*passed, *remaining][:wanted]]
    if len(drawn) < wanted or len(none) < wanted:
        raise ValueError(f"not enough other rows: {len(retrieved)} retrieved rows need {wanted} "
                         f"random and {wanted} none, but {len(others)} other rows gave "
                         f"{len(drawn)} random and {len(none)} none")
    return [*retrieved, *drawn, *none]


def _pair(match: dict) -> tuple[str, str]:
    return normalize(match["source_text"]), normalize(match["target_text"])


def check_own(row: dict) -> None:
    """No match may equal its own row's English or Kannada: the memory would hold the answer."""
    en, kn = normalize(row["source_text"]), normalize(row["target_text"])
    for match in row["matches"]:
        match_en, match_kn = _pair(match)
        if match_en == en or match_kn == kn:
            raise SystemExit(f"row {row['id']}: a match equals the row's own English or Kannada. "
                             "The translation memory overlaps this split (SPEC-002).")


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(tm_dir: Path, retriever) -> dict:
    """What the matches depend on, apart from the split file."""
    return {"k": TOP_K,
            "tm": {name: file_sha256(Path(tm_dir) / name) for name in ("tm.db", "tm.index")},
            "retriever": {"floor": retriever.floor, "pool": retriever.pool,
                          "weights": dict(retriever.weights)}}


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_examples(split: str, data_dir: Path, retriever, retrieval: dict,
                   save_every: int = SAVE_EVERY) -> list[dict]:
    """Write or finish `<data_dir>/examples/<split>.jsonl` and return its rows."""
    source = Path(data_dir) / f"{split}.jsonl"
    rows = read_jsonl(source)
    out = Path(data_dir) / "examples" / f"{split}.jsonl"
    meta_path = out.with_suffix(".meta.json")
    meta = {"split": split, "split_sha256": file_sha256(source), "rows": len(rows), **retrieval}
    done = _resume(out, meta_path, meta, rows)

    out.parent.mkdir(parents=True, exist_ok=True)
    if not done:
        tmp = meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        tmp.replace(meta_path)
    for start in range(len(done), len(rows), save_every):
        chunk = [{**r, "matches": retriever.search(r["source_text"], k=TOP_K)}
                 for r in rows[start : start + save_every]]
        for row in chunk:
            check_own(row)
        with out.open("ab") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chunk).encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        done += chunk
        print(f"{split}: {len(done)} of {len(rows)}", flush=True)
    return done


def _resume(out: Path, meta_path: Path, meta: dict, rows: list[dict]) -> list[dict]:
    """The rows already written; a half-written last line is cut off."""
    if not out.is_file() or out.stat().st_size == 0:
        return []
    restart = f"Delete {out} and {meta_path} to write it again."
    if not meta_path.is_file():
        raise SystemExit(f"{out} has no record of what it was made from. {restart}")
    old = json.loads(meta_path.read_text(encoding="utf-8"))
    changed = sorted(k for k in {*old, *meta} if old.get(k) != meta.get(k))
    if changed:
        raise SystemExit(f"{out} was written from a different split file, translation memory or "
                         f"retriever settings (changed: {', '.join(changed)}). {restart}")
    data = out.read_bytes()
    whole = data[: data.rfind(b"\n") + 1]
    try:
        done = [json.loads(line) for line in whole.decode("utf-8").split("\n")[:-1]]
        ids = [r["id"] for r in done]
    except (ValueError, KeyError) as error:
        raise SystemExit(f"{out} is damaged ({error}). {restart}") from error
    if ids != [r["id"] for r in rows[: len(done)]]:
        raise SystemExit(f"{out} does not follow the order of the split. {restart}")
    if len(whole) < len(data):
        with out.open("r+b") as f:
            f.truncate(len(whole))
    for row in done:
        check_own(row)
    return done


def lower_priority() -> None:
    """Below normal, so the laptop stays usable (as spikes/001/rerun.py)."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):  # BELOW_NORMAL
        raise OSError("could not lower process priority")


def _load_retriever(tm_dir: Path, device: str):
    from src.retriever.retriever import SemanticRetriever

    return SemanticRetriever.load(tm_dir, device=device)


def main(argv: list[str] | None = None, load_retriever=_load_retriever,
         save_every: int = SAVE_EVERY) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--tm-dir", type=Path, default=Path("data/tm_store"))
    args = ap.parse_args(argv)
    refused = [s for s in args.splits if s not in SPLITS]
    if refused:
        ap.error(f"refused split {refused[0]!r}: only {', '.join(SPLITS)}. "
                 "`test` is read once, in Review 2.")
    missing = [s for s in args.splits if not (args.data_dir / f"{s}.jsonl").is_file()]
    if missing:
        raise SystemExit(f"missing {args.data_dir / (missing[0] + '.jsonl')}: build the data first "
                         "(SPEC-002).")

    # Local caches only: nothing is downloaded.
    os.environ.setdefault("HF_HOME", "D:\\hf-cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    lower_priority()
    retriever = load_retriever(args.tm_dir, args.device)
    retrieval = fingerprint(args.tm_dir, retriever)
    for split in args.splits:
        rows = write_examples(split, args.data_dir, retriever, retrieval, save_every)
        shares = ", ".join(
            f">= {t}: {sum(bool(r['matches']) and r['matches'][0]['dense_score'] >= t for r in rows) / max(len(rows), 1):.1%}"
            for t in SHARES)
        print(f"{split}: {len(rows)} rows, first match {shares}")


if __name__ == "__main__":
    main()
