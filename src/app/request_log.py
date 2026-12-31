"""SQLite log of requests and their matches (er-diagram-diagram6.uml)."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS translation_request (
    request_id TEXT PRIMARY KEY, source_text TEXT, source_lang TEXT, target_lang TEXT,
    created_at TIMESTAMP, baseline_output TEXT, ramt_output TEXT, retrieval_used BOOLEAN);
CREATE TABLE IF NOT EXISTS retrieval_match (
    request_id TEXT REFERENCES translation_request(request_id), tm_entry_id TEXT,
    rank_no INTEGER, similarity_score FLOAT, accepted BOOLEAN);
"""


class RequestLog:
    def __init__(self, path: Path):
        self.path = Path(path)

    def write(self, request_id: str, source_text: str, baseline_output: str | None,
              ramt_output: str | None, retrieval_used: bool, matches: list[dict]) -> None:
        """Each match has entry_id, rank, dense_score and accepted."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A connection per write: requests run on different threads.
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(_SCHEMA)
            with db:
                db.execute(
                    "INSERT INTO translation_request VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (request_id, source_text, "eng_Latn", "kan_Knda",
                     datetime.now(timezone.utc).isoformat(), baseline_output,
                     ramt_output, retrieval_used))
                db.executemany(
                    "INSERT INTO retrieval_match VALUES (?, ?, ?, ?, ?)",
                    [(request_id, m["entry_id"], m["rank"], m["dense_score"], m["accepted"])
                     for m in matches])
