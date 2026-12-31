import sqlite3

import numpy as np

from src.data.text import pair_id
from src.tm_indexer.index import build_index, load_index, save_index
from src.tm_indexer.store import TranslationMemoryRepository
from tests.fakes import FakeEncoder


def make_rows(n):
    return [
        {"id": pair_id(f"sentence number {i}"), "source_text": f"sentence number {i}",
         "target_text": f"ಅನುವಾದ {i}", "domain": "general", "corpus_source": "bpcc_daily",
         "align_score": 0.9}
        for i in range(n)
    ]


def test_schema_columns(tmp_path):
    repo = TranslationMemoryRepository(tmp_path / "tm.db")
    repo.create()
    con = sqlite3.connect(tmp_path / "tm.db")
    info = {r[1]: (r[2], r[5]) for r in con.execute("PRAGMA table_info(translation_memory_entry)")}
    con.close()
    assert {k: v[0] for k, v in info.items()} == {
        "id": "TEXT", "faiss_vector_id": "INTEGER", "source_text": "TEXT", "target_text": "TEXT",
        "source_lang": "TEXT", "target_lang": "TEXT", "domain": "TEXT", "corpus_source": "TEXT",
        "created_at": "TEXT",
    }
    assert info["id"][1] == 1  # primary key


def test_vector_ids_sequential(tmp_path):
    repo = TranslationMemoryRepository(tmp_path / "tm.db")
    repo.create()
    repo.add(make_rows(5))
    got = repo.get_by_vector_ids([4, 0, 2])
    assert [g["faiss_vector_id"] for g in got] == [4, 0, 2]
    assert got[0]["source_text"] == "sentence number 4"
    assert got[0]["source_lang"] == "eng_Latn" and got[0]["target_lang"] == "kan_Knda"
    assert got[0]["created_at"].endswith("+00:00") or got[0]["created_at"].endswith("Z")


def test_ids_resolve_after_reopen(tmp_path):
    rows = make_rows(200)
    enc = FakeEncoder(dim=32)
    vecs = enc.encode([r["source_text"] for r in rows])
    repo = TranslationMemoryRepository(tmp_path / "tm.db")
    repo.create()
    repo.add(rows)
    save_index(build_index(vecs), tmp_path / "tm.index")
    del repo

    repo2 = TranslationMemoryRepository(tmp_path / "tm.db")
    index = load_index(tmp_path / "tm.index")
    for i in (0, 57, 199):
        q = enc.encode([rows[i]["source_text"]])
        _, ids = index.search(q, 1)
        hit = repo2.get_by_vector_ids([int(ids[0][0])])[0]
        assert hit["source_text"] == rows[i]["source_text"]


def test_count_equals_ntotal(tmp_path):
    rows = make_rows(120)
    vecs = FakeEncoder(dim=32).encode([r["source_text"] for r in rows])
    repo = TranslationMemoryRepository(tmp_path / "tm.db")
    repo.create()
    repo.add(rows)
    index = build_index(vecs)
    assert repo.count() == index.ntotal == 120
