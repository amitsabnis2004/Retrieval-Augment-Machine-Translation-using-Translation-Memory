import json
import shutil
import sqlite3

import pytest

from src.data.build import build
from src.data.verify import verify
from tests.fakes import FakeEncoder


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("verify")
    build("fixture", out, encoder=FakeEncoder())
    return out


@pytest.fixture
def copy(built, tmp_path):
    return shutil.copytree(built, tmp_path / "data")


def test_a_good_build_passes(built):
    r = verify("fixture", built, FakeEncoder())
    assert all(r["ok"].values()), r
    assert r["pairs_of_sets_checked"] == 21 and r["sizes"]["tm"] == r["index_vectors"] > 0


def test_a_tm_sentence_in_val_is_found(copy):
    con = sqlite3.connect(copy / "tm_store" / "tm.db")
    source, target = con.execute("SELECT source_text, target_text FROM translation_memory_entry").fetchone()
    con.close()
    path = copy / "processed" / "val.jsonl"
    row = json.loads(path.read_text(encoding="utf-8").split("\n")[0])
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**row, "source_text": source.upper(), "target_text": target}, ensure_ascii=False) + "\n")
    r = verify("fixture", copy, FakeEncoder())
    assert not r["ok"]["AC-2"] and r["overlaps"]["tm/val"] >= 1
    assert not r["ok"]["AC-6 hashes and sizes"] and r["changed_files"] == ["processed/val.jsonl"]


def test_two_swapped_vector_ids_are_found(copy):
    con = sqlite3.connect(copy / "tm_store" / "tm.db")
    with con:
        for old, new in ((0, -1), (1, 0), (-1, 1)):
            con.execute("UPDATE translation_memory_entry SET faiss_vector_id = ? WHERE faiss_vector_id = ?", (new, old))
    con.close()
    assert not verify("fixture", copy, FakeEncoder())["ok"]["AC-3"]
