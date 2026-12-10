"""SQLite translation memory repository."""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = ["id", "faiss_vector_id", "source_text", "target_text", "source_lang",
           "target_lang", "domain", "corpus_source", "created_at"]


class TranslationMemoryRepository:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def create(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        con = self._connect()
        with con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS translation_memory_entry ("
                "id TEXT PRIMARY KEY, faiss_vector_id INTEGER UNIQUE, source_text TEXT, "
                "target_text TEXT, source_lang TEXT, target_lang TEXT, domain TEXT, "
                "corpus_source TEXT, created_at TEXT)"
            )
        con.close()

    def add(self, rows: list[dict]) -> None:
        """faiss_vector_id is 0..n-1 in input order (after any existing rows)."""
        now = datetime.now(timezone.utc).isoformat()
        con = self._connect()
        with con:
            start = con.execute("SELECT COUNT(*) FROM translation_memory_entry").fetchone()[0]
            con.executemany(
                "INSERT INTO translation_memory_entry VALUES (?,?,?,?,?,?,?,?,?)",
                [(r["id"], start + i, r["source_text"], r["target_text"], "eng_Latn",
                  "kan_Knda", r.get("domain", "general"), r.get("corpus_source", ""), now)
                 for i, r in enumerate(rows)],
            )
        con.close()

    def get_by_vector_ids(self, ids: list[int]) -> list[dict]:
        con = self._connect()
        out = []
        for i in ids:
            row = con.execute(
                "SELECT * FROM translation_memory_entry WHERE faiss_vector_id = ?", (int(i),)
            ).fetchone()
            if row is not None:
                out.append(dict(row))
        con.close()
        return out

    def count(self) -> int:
        con = self._connect()
        n = con.execute("SELECT COUNT(*) FROM translation_memory_entry").fetchone()[0]
        con.close()
        return n
