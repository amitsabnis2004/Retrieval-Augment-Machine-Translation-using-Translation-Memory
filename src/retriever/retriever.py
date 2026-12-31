"""Semantic retriever: FAISS pool, floor filter, signals, weighted rerank (SPEC-003)."""
import os

# faiss and torch each ship an OpenMP runtime; see src/data/build.py. Set before either loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import logging  # noqa: E402
import threading  # noqa: E402
from pathlib import Path  # noqa: E402

from src.data.text import normalize  # noqa: E402
from src.embeddings.labse import EmbeddingService  # noqa: E402
from src.retriever.signals import length_ratio, lexical_overlap, name_match, number_match  # noqa: E402
from src.tm_indexer.index import load_index  # noqa: E402
from src.tm_indexer.store import TranslationMemoryRepository  # noqa: E402

EQUAL_WEIGHTS = {"dense_score": 1.0, "lexical_overlap": 1.0, "number_match": 1.0,
                 "name_match": 1.0, "length_ratio": 1.0}
log = logging.getLogger(__name__)


class SemanticRetriever:
    def __init__(self, encoder, repository: TranslationMemoryRepository, index, floor: float = 0.5,
                 weights: dict[str, float] = EQUAL_WEIGHTS, pool: int = 50):
        self.encoder = encoder
        self.repository = repository
        self.index = index
        self.floor = floor
        self.weights = dict(weights)
        self.pool = pool
        # A fast tokenizer raises if two threads use it at once.
        self._lock = threading.Lock()

    @classmethod
    def load(cls, tm_dir: Path = Path("data/tm_store"), device: str = "cpu") -> "SemanticRetriever":
        db_path, index_path = Path(tm_dir) / "tm.db", Path(tm_dir) / "tm.index"
        for path in (db_path, index_path):
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing. Build it with: python -m src.data.build --scale review1")
        repository, index = TranslationMemoryRepository(db_path), load_index(index_path)
        rows = repository.count()
        if rows != index.ntotal:
            raise RuntimeError(f"{db_path} has {rows} rows but {index_path} has {index.ntotal} vectors. "
                               "Rebuild the translation memory.")
        return cls(EmbeddingService(device=device), repository, index)

    def search(self, text: str, k: int = 5, domain: str | None = None) -> list[dict]:
        """Best first. Empty input, or nothing above the floor, gives []."""
        if not text or not text.strip():
            return []
        with self._lock:
            is_too_long = getattr(self.encoder, "is_too_long", None)
            if is_too_long and is_too_long(text):
                log.warning("Input is over the encoder's limit and is truncated for retrieval only.")
            vectors = self.encoder.encode([text])
        scores, ids = self.index.search(vectors, self.pool)
        dense = {int(i): min(max(float(s), 0.0), 1.0) for s, i in zip(scores[0], ids[0]) if i >= 0}
        dense = {i: s for i, s in dense.items() if s >= self.floor}
        matches = [self._match(text, row, dense[row["faiss_vector_id"]], domain)
                   for row in self.repository.get_by_vector_ids(list(dense))]
        matches.sort(key=lambda m: (-m["rerank_score"], -m["dense_score"], m["entry_id"]))

        seen, out = set(), []
        for m in matches:
            key = (normalize(m["source_text"]), normalize(m["target_text"]))
            if key in seen:
                continue
            if len(out) >= k:
                break
            seen.add(key)
            out.append({**m, "rank": len(out) + 1})
        return out

    def _match(self, text: str, row: dict, dense_score: float, domain: str | None) -> dict:
        source = row["source_text"]
        match = {
            "entry_id": row["id"], "source_text": source, "target_text": row["target_text"],
            "domain": row["domain"], "dense_score": dense_score,
            "lexical_overlap": lexical_overlap(text, source),
            "number_match": number_match(text, source), "name_match": name_match(text, source),
            "same_domain": domain is not None and row["domain"] == domain,
            "length_ratio": length_ratio(text, source),
        }
        total = sum(self.weights.values())
        match["rerank_score"] = sum(w * float(match[name]) for name, w in self.weights.items()) / total
        return match
