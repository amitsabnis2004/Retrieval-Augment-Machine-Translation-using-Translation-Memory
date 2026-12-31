"""Score one predictions file into results/<date>-<name>/."""
import hashlib
import json
import platform
import subprocess
from datetime import date
from importlib.metadata import version
from pathlib import Path

from src.evaluation import metrics

FIELDS = {
    "id": str,
    "source_text": str,
    "reference": str,
    "output": str,
    "matches": list,
    "accepted": bool,
}
REPO = Path(__file__).resolve().parents[2]


def load_predictions(path: Path) -> list[dict]:
    rows, seen = [], set()
    # split on "\n" only: str.splitlines also breaks on U+2028, which JSON allows in a string
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        where = f"{path} line {number}"
        row = json.loads(line)
        for field, kind in FIELDS.items():
            if not isinstance(row.get(field), kind):
                raise ValueError(f"{where}: field '{field}' must be a {kind.__name__}")
        if not row["id"]:
            raise ValueError(f"{where}: field 'id' is empty")
        if row["id"] in seen:
            raise ValueError(f"{where}: duplicate id '{row['id']}'")
        seen.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def _group(rows: list[dict], bertscore_fn) -> dict:
    names = ("chrfpp", "bleu", "meteor", "bertscore")
    if not rows:
        return {"n": 0, **dict.fromkeys(names)}
    outputs = metrics.nfc(r["output"] for r in rows)
    references = metrics.nfc(r["reference"] for r in rows)
    return {
        "n": len(rows),
        "chrfpp": metrics.chrfpp(outputs, references),
        "bleu": metrics.bleu(outputs, references),
        "meteor": metrics.meteor(outputs, references),
        "bertscore": None if bertscore_fn is None else bertscore_fn(outputs, references),
    }


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout.strip()


def score_file(
    path: Path,
    name: str,
    out: Path = Path("results"),
    bertscore_fn=None,
    config: dict | None = None,
) -> dict:
    path = Path(path)
    rows = load_predictions(path)
    run_dir = Path(out) / f"{date.today().isoformat()}-{name}"
    exists = f"{run_dir} already exists; results are never overwritten, use another --name"
    if run_dir.exists():
        raise FileExistsError(exists)

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    matched = [r for r in rows if r["accepted"]]
    summary = {
        "run_id": f"{run_dir.name}-{digest[:8]}",
        "input": str(path),
        "input_sha256": digest,
        "config": config or {},
        "code_commit": _git("rev-parse", "HEAD"),
        "code_dirty": bool(_git("status", "--porcelain")),
        "versions": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("sacrebleu", "nltk", "numpy", "bert-score")},
        },
        "bleu_signature": metrics.bleu_signature(),
        "meteor_note": metrics.METEOR_NOTE,
        "bertscore_model": None if bertscore_fn is None else metrics.BERTSCORE_MODEL,
        "match_share": len(matched) / len(rows),
        "empty_outputs": sum(not r["output"].strip() for r in rows),
        "all": _group(rows, bertscore_fn),
        "matched": _group(matched, bertscore_fn),
        "unmatched": _group([r for r in rows if not r["accepted"]], bertscore_fn),
    }

    try:
        run_dir.mkdir(parents=True)
    except FileExistsError:
        raise FileExistsError(exists) from None
    with (run_dir / "sentences.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            scored = {**row, "chrfpp": metrics.sentence_chrfpp(row["output"], row["reference"])}
            f.write(json.dumps(scored, ensure_ascii=False) + "\n")
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
