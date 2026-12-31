"""Translate a split with one of the SPEC-005 systems, as a SPEC-004 predictions file.

    python -m src.models.predict --run <run> --split val --system retrieved

Run with PYTHONHASHSEED=0 (SPEC-005). Progress is saved every 200 rows; run the same command
again to resume. Batches are fixed by the whole split, not by what is left, because beam search
output can depend on the batch. Importing this module does not load torch.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from src.data.text import normalize
from src.models.translation import BATCH_SIZE, TranslationService

SPLITS = ("val", "gate_train", "gate_dev")  # never test
SYSTEMS = ("untuned", "adapter_none", "retrieved", "random", "untuned_retrieved")
# The same offers as "retrieved", with the adapter off; its fallback is the untuned model.
UNTUNED = ("untuned", "untuned_retrieved")
WITH_MATCHES = ("retrieved", "untuned_retrieved")
SAVE_EVERY = 200
SEED = 42
EXAMPLES_DIR = Path("data/processed/examples")
OUT_DIR = Path("data/predictions")
RUNS_DIR = Path("runs")


def _example_key(match: dict) -> str:
    return normalize(match["source_text"])


def random_offers(rows: list[dict], seed: int = SEED) -> list[list[dict]]:
    """For each row, the first match of another row that is not the row's own first match.
    Empty where no other row has one."""
    donors = [i for i, r in enumerate(rows) if r["matches"]]
    random.Random(seed).shuffle(donors)
    place = {i: p for p, i in enumerate(donors)}
    offers, unplaced = [], 0
    for i, row in enumerate(rows):
        if i in place:
            start = place[i] + 1
        else:
            start, unplaced = unplaced, unplaced + 1
        own = _example_key(row["matches"][0]) if row["matches"] else None
        offer = []
        for step in range(len(donors)):
            j = donors[(start + step) % len(donors)]
            if j != i and _example_key(rows[j]["matches"][0]) != own:
                offer = rows[j]["matches"][:1]
                break
        offers.append(offer)
    return offers


def _read_examples(data: bytes, path: Path) -> list[dict]:
    rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    seen = set()
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"{path}: duplicate id {row['id']!r}")
        seen.add(row["id"])
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def _adapter_hash(folder: Path) -> str:
    if not folder.is_dir():
        raise FileNotFoundError(f"no adapter folder: {folder}")
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _line(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")


def _saved_rows(progress: Path, header: dict) -> dict[str, dict]:
    """Rows of an earlier attempt at exactly this job, up to the first unfinished or damaged line."""
    if not progress.is_file():
        return {}
    lines = progress.read_bytes().split(b"\n")[:-1]  # the last piece has no newline yet
    values = []
    for line in lines:
        try:
            values.append(json.loads(line.decode("utf-8")))
        except ValueError:
            break
    if not values or values[0] != header:
        return {}
    return {row["id"]: row for row in values[1:]}


def _replace(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def predict(run: str, split: str, system: str, examples_dir: Path = EXAMPLES_DIR,
            out_dir: Path = OUT_DIR, runs_dir: Path = RUNS_DIR, device: str = "cuda",
            batch_size: int = BATCH_SIZE, save_every: int = SAVE_EVERY, service=None) -> Path:
    """Writes <out_dir>/<run>/<split>/<system>.jsonl in the split's order and returns its path."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r} is not allowed; use one of {', '.join(SPLITS)}")
    if system not in SYSTEMS:
        raise ValueError(f"system {system!r} is not one of {', '.join(SYSTEMS)}")
    source = Path(examples_dir) / f"{split}.jsonl"
    data = source.read_bytes()
    rows = _read_examples(data, source)

    folder = Path(out_dir) / run / split
    out = folder / f"{system}.jsonl"
    progress = folder / f"{system}.progress.jsonl"
    if out.exists():
        raise FileExistsError(f"{out} already exists; move it away to translate again")

    adapter = None if system == "untuned" else Path(runs_dir) / run / "adapter"
    header = {"run": run, "split": split, "system": system, "batch_size": batch_size,
              "device": device, "fallback": "untuned" if system == "untuned_retrieved" else "trained",
              "input_sha256": hashlib.sha256(data).hexdigest(),
              "adapter_sha256": None if adapter is None else _adapter_hash(adapter)}

    if system in WITH_MATCHES:
        offered = [r["matches"][:1] for r in rows]
    elif system == "random":
        offered = random_offers(rows)
    else:
        offered = [[] for _ in rows]

    order = sorted(range(len(rows)), key=lambda i: (len(rows[i]["source_text"]), i))
    chunks = [order[s : s + batch_size] for s in range(0, len(order), batch_size)]
    saved = _saved_rows(progress, header)
    # A batch that was only partly saved is translated again, whole.
    done = {}
    for chunk in chunks:
        if all(rows[i]["id"] in saved for i in chunk):
            done.update((i, saved[rows[i]["id"]]) for i in chunk)

    folder.mkdir(parents=True, exist_ok=True)
    _replace(progress, _line(header) + b"".join(map(_line, done.values())))
    todo = [c for c in chunks if c[0] not in done]
    if todo and service is None:
        service = TranslationService.load(adapter, device)

    pending: list[bytes] = []

    def flush() -> None:
        with progress.open("ab") as f:
            f.write(b"".join(pending))
            f.flush()
            os.fsync(f.fileno())
        pending.clear()
        print(f"{len(done)}/{len(rows)} rows", flush=True)

    for chunk in todo:
        texts = [rows[i]["source_text"] for i in chunk]
        matches = [offered[i] for i in chunk]
        outputs = service.translate_batch(texts, matches, batch_size=batch_size,
                                          untuned=system in UNTUNED)
        for i, output in zip(chunk, outputs, strict=True):
            row = rows[i]
            done[i] = {
                "id": row["id"],
                "source_text": row["source_text"],
                "reference": row["target_text"],
                "output": output,
                "matches": row["matches"] if system in WITH_MATCHES else offered[i],
                "accepted": bool(offered[i]) and bool(service.fitting(row["source_text"], offered[i])),
            }
            pending.append(_line(done[i]))
        if len(pending) >= save_every:
            flush()
    if pending:
        flush()

    _replace(out, b"".join(_line(done[i]) for i in range(len(rows))))
    progress.unlink()
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.models.predict")
    parser.add_argument("--run", required=True, help="run folder name under --runs")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument("--examples", type=Path, default=EXAMPLES_DIR)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if os.environ.get("PYTHONHASHSEED") != "0":
        print("warning: PYTHONHASHSEED is not 0; placeholder numbering can differ between runs")
    try:
        print(predict(args.run, args.split, args.system, args.examples, args.out, args.runs,
                      args.device))
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
