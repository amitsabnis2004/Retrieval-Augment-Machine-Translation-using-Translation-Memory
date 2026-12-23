"""Corpus loaders: BPCC, Samanantar and evaluation texts (SPEC-002 section 6).

Every loader is a plain generator or function, so tests can point `root` at the
fixture in tests/fixtures/data/ and never touch the network.
"""
import csv
import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Iterator

from src.data.text import normalize

BPCC_PARTS = ("wiki", "daily", "ilci", "massive")
# BPCC TSV header (checked on the real files): src_lang, tgt_lang, src, tgt.
BPCC_COLUMNS = 4
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_RAW = Path("data/raw/flores")
FLORES_FILES = [f"flores200_dataset/{d}/{lang}.{d}" for d in ("dev", "devtest") for lang in ("eng_Latn", "kan_Knda")]
IN22_REPOS = ("ai4bharat/IN22-Gen", "ai4bharat/IN22-Conv")
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def hf_token() -> str | None:
    """HF_TOKEN from the environment, else from .env. Never print the value."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN"):
                return line.split("=", 1)[1].strip().strip("\"'")
    return None


def _read_tsv(path: Path, stats: dict | None) -> Iterator[list[str]]:
    """Rows of a 4-column TSV after the header. A line with any other column count is skipped and counted."""
    with path.open(encoding="utf-8", newline="\n") as f:
        next(f, None)
        for line in f:
            fields = line.rstrip("\n").rstrip("\r").split("\t")
            if len(fields) != BPCC_COLUMNS:
                if stats is not None:
                    stats["bad_rows"] = stats.get("bad_rows", 0) + 1
                continue
            yield fields


def load_bpcc(part: str, root: Path | None = None, stats: dict | None = None) -> Iterator[dict]:
    """Yield {source_text, target_text, corpus_source} from `<part>/kan_Knda.tsv`."""
    if part not in BPCC_PARTS:
        raise ValueError(f"unknown BPCC part {part!r}; expected one of {BPCC_PARTS}")
    if root is not None:
        path = Path(root) / part / "kan_Knda.tsv"
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download("ai4bharat/BPCC", f"{part}/kan_Knda.tsv", repo_type="dataset", token=hf_token()))
    for fields in _read_tsv(path, stats):
        yield {"source_text": fields[2], "target_text": fields[3], "corpus_source": f"bpcc_{part}"}


def load_samanantar(limit: int, root: Path | None = None) -> Iterator[dict]:
    """Stream up to `limit` rows of ai4bharat/samanantar config kn (or `<root>/samanantar/kan_Knda.tsv`)."""
    if limit <= 0:
        return
    if root is not None:
        path = Path(root) / "samanantar" / "kan_Knda.tsv"
        rows = ({"src": f[2], "tgt": f[3]} for f in _read_tsv(path, None)) if path.exists() else iter(())
    else:
        from datasets import load_dataset

        def stream(token=None):
            kw = {"token": token} if token else {}
            return iter(load_dataset("ai4bharat/samanantar", "kn", split="train", streaming=True, **kw))

        try:
            rows = stream()
            first = next(rows)
        except Exception:
            rows = stream(hf_token())
            first = next(rows)
        rows = _chain(first, rows)
    for i, r in enumerate(rows):
        if i >= limit:
            return
        yield {"source_text": r.get("src") or "", "target_text": r.get("tgt") or "", "corpus_source": "samanantar"}


def _chain(first, rest):
    yield first
    yield from rest


def ensure_flores(raw: Path = FLORES_RAW) -> Path:
    """Download the FLORES-200 tarball into `raw` and extract the dev/devtest English and Kannada files only."""
    raw.mkdir(parents=True, exist_ok=True)
    if all((raw / m).exists() for m in FLORES_FILES):
        return raw / "flores200_dataset"
    tar_path = raw / "flores200_dataset.tar.gz"
    if not tar_path.exists():
        urllib.request.urlretrieve(FLORES_URL, tar_path)
    with tarfile.open(tar_path) as tar:
        members = {i.name.removeprefix("./"): i for i in tar.getmembers()}  # archive names start with "./"
        for m in FLORES_FILES:
            member = members[m]
            member.name = m  # fixed name: nothing from the archive chooses the path
            tar.extract(member, raw)
    return raw / "flores200_dataset"


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _flores_texts(base: Path) -> set[str]:
    out: set[str] = set()
    for split in ("dev", "devtest"):
        for lang in ("eng_Latn", "kan_Knda"):
            path = base / split / f"{lang}.{split}"
            if path.exists():
                out.update(normalize(t) for t in _lines(path))
    return out


def _in22_texts(root: Path | None) -> set[str]:
    out: set[str] = set()
    if root is not None:
        for path in sorted((Path(root) / "eval" / "in22").glob("*.tsv")):
            with path.open(encoding="utf-8", newline="\n") as f:
                for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    out.update(normalize(row[c]) for c in ("eng_Latn", "kan_Knda"))
        return out
    from datasets import load_dataset

    for repo in IN22_REPOS:  # gated: raises if access has not been granted
        ds = load_dataset(repo, token=hf_token())
        n = 0
        for split in ds.values():
            # The dataset card shows `sentence_<lang>` columns; the fixture uses `<lang>`. Accept both.
            cols = [_in22_column(split.column_names, lang, repo) for lang in ("eng_Latn", "kan_Knda")]
            for row in split:
                out.update(normalize(row[c]) for c in cols if row[c])
                n += 1
        if n == 0:
            raise ValueError(f"{repo} loaded with no rows")
    return out


def _in22_column(columns: list[str], lang: str, repo: str) -> str:
    for c in (lang, f"sentence_{lang}"):
        if c in columns:
            return c
    raise ValueError(f"{repo}: no {lang} column; columns are {columns}")


def load_eval_texts(root: Path | None = None) -> set[str]:
    """Normalized English and Kannada of FLORES-200 dev/devtest and IN22-Gen/Conv (the leak ban list)."""
    base = Path(root) / "eval" / "flores" if root is not None else ensure_flores()
    return _flores_texts(base) | _in22_texts(root)
