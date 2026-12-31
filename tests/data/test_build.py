import hashlib
import json
import sqlite3

import pytest

from src.data import scales
from src.data.build import _load, apply_cutoffs, build
from src.data.sources import load_eval_texts
from src.data.text import normalize
from src.tm_indexer.index import load_index
from tests.fakes import FakeEncoder

SPLITS = ["train", "gate_train", "gate_dev", "val", "test"]
INJECTED = json.loads((scales.FIXTURE_ROOT / "injected.json").read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def outputs(out):
    sets = {s: read_jsonl(out / "processed" / f"{s}.jsonl") for s in SPLITS}
    con = sqlite3.connect(out / "tm_store" / "tm.db")
    sets["tm"] = [dict(zip(("id", "source_text", "target_text"), r)) for r in
                  con.execute("SELECT id, source_text, target_text FROM translation_memory_entry")]
    con.close()
    return sets


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("build")
    manifest = build("fixture", out, encoder=FakeEncoder())
    return out, manifest


def test_fixture_build_counts(built):
    out, m = built
    r = m["rejected"]
    assert r["empty"] == INJECTED["injected"]["empty"]
    assert r["wrong_script"] >= INJECTED["injected"]["wrong_script"]
    assert r["length_ratio"] >= INJECTED["injected"]["length_ratio"]
    assert m["bad_rows"] == INJECTED["injected"]["malformed"]
    assert m["counts"]["loaded"]["all"] == INJECTED["good_rows"]
    assert m["dropped"]["dedupe"] >= INJECTED["injected"]["exact_dup"] + INJECTED["injected"]["near_dup"]
    assert m["dropped"]["leaks"] >= len(INJECTED["eval_sentences"]["flores_dev"]) + len(INJECTED["eval_sentences"]["in22"])
    banned = load_eval_texts(scales.FIXTURE_ROOT)
    assert len(banned) >= 10
    for rows in outputs(out).values():
        for row in rows:
            assert normalize(row["source_text"]) not in banned
            assert normalize(row["target_text"]) not in banned


def test_no_overlap_any_pair(built):
    out, _ = built
    sets = outputs(out)
    keys = {n: {normalize(r["source_text"]) for r in rows} | {normalize(r["target_text"]) for r in rows}
            for n, rows in sets.items()}
    names = sorted(keys)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not keys[a] & keys[b], (a, b)


def test_db_rows_equal_index(built):
    out, _ = built
    con = sqlite3.connect(out / "tm_store" / "tm.db")
    ids = [r[0] for r in con.execute("SELECT faiss_vector_id FROM translation_memory_entry ORDER BY faiss_vector_id")]
    con.close()
    index = load_index(out / "tm_store" / "tm.index")
    assert len(ids) == index.ntotal > 0
    assert ids == list(range(index.ntotal))


def mapping(out):
    con = sqlite3.connect(out / "tm_store" / "tm.db")
    rows = con.execute("SELECT id, faiss_vector_id, source_text, target_text FROM translation_memory_entry "
                       "ORDER BY id").fetchall()
    con.close()
    return rows


def test_rebuild_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build("fixture", a, encoder=FakeEncoder())
    build("fixture", b, encoder=FakeEncoder())
    for s in SPLITS:
        assert (a / "processed" / f"{s}.jsonl").read_bytes() == (b / "processed" / f"{s}.jsonl").read_bytes()
    assert mapping(a) == mapping(b)
    q = FakeEncoder().encode([r[2] for r in mapping(a)[:20]])
    da, ia = load_index(a / "tm_store" / "tm.index").search(q, 5)
    db, ib = load_index(b / "tm_store" / "tm.index").search(q, 5)
    assert (ia == ib).all() and (da == db).all()


def test_shortfall_recorded(tmp_path, monkeypatch):
    short = dict(scales.SCALES["fixture"], sizes={**scales.SCALES["fixture"]["sizes"], "tm": 5000})
    monkeypatch.setitem(scales.SCALES, "fixture_short", short)
    m = build("fixture_short", tmp_path, encoder=FakeEncoder())
    assert m["shortfall"]["tm"] > 0
    for name in ("train", "gate_train", "gate_dev", "val", "test"):
        assert m["shortfall"][name] == 0
    assert m["split_sizes"]["tm"] == 5000 - m["shortfall"]["tm"]


def test_manifest_fields(built):
    out, m = built
    for key in ("scale", "seed", "created_at", "sources", "counts", "thresholds", "split_sizes",
                "shortfall", "efSearch", "hashes", "versions", "rejected", "unused_rows"):
        assert key in m, key
    assert m["seed"] == 42 and m["scale"] == "fixture"
    assert m["sources"]["bpcc_daily"]["licence"] == "CC-BY-4.0"
    assert set(m["counts"]) >= {"loaded", "after_reject", "after_align", "after_dedupe", "after_leaks"}
    assert "bpcc_daily" in m["counts"]["after_leaks"]
    assert set(m["thresholds"]) >= {"align", "align_strict"}
    for lib in ("transformers", "sentence-transformers", "faiss", "datasets"):
        assert lib in m["versions"]
    for rel, digest in m["hashes"].items():
        if rel != "tm_store/tm.db:content":
            assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == digest
    on_disk = json.loads((out / "manifests" / "fixture.json").read_text(encoding="utf-8"))
    assert on_disk["hashes"] == m["hashes"]


def test_stop_after_align_writes_scored_pool(tmp_path):
    m = build("fixture", tmp_path, encoder=FakeEncoder(), stop_after="align")
    rows = read_jsonl(tmp_path / "processed" / "pool_scored.jsonl")
    # every row that passed the filters, before the alignment cut, dedupe and leak removal
    assert len(rows) == m["counts"]["after_reject"]["all"]
    assert all(isinstance(r["align_score"], float) for r in rows)
    assert set(rows[0]) == {"id", "source_text", "target_text", "domain", "corpus_source", "align_score"}
    assert [r["id"] for r in rows] == sorted(r["id"] for r in rows)
    banned = load_eval_texts(scales.FIXTURE_ROOT)
    assert any(normalize(r["source_text"]) in banned for r in rows)  # leak removal has not run
    assert sorted(p.name for p in (tmp_path / "processed").iterdir()) == ["pool_scored.jsonl"]
    assert not (tmp_path / "tm_store").exists() and not (tmp_path / "manifests").exists()


def test_outputs_are_nfc(tmp_path):
    import unicodedata

    manifest = build("fixture", tmp_path, encoder=FakeEncoder())
    assert manifest["nfc_changed"] >= 0
    for f in (tmp_path / "processed").glob("*.jsonl"):
        text = f.read_text(encoding="utf-8")
        assert unicodedata.is_normalized("NFC", text), f.name


def _with_align(monkeypatch, align):
    monkeypatch.setitem(scales.SCALES, "fixture_align", dict(scales.SCALES["fixture"], align=align))


def test_each_source_has_its_own_cutoff():
    rows = [{"corpus_source": s, "align_score": a} for s in ("a", "b", "c") for a in (0.75, 0.85, 0.9)]
    kept = apply_cutoffs(rows, {"default": 0.75, "b": 0.85, "c": None})
    assert [(r["corpus_source"], r["align_score"]) for r in kept] == [
        ("a", 0.75), ("a", 0.85), ("a", 0.9), ("b", 0.85), ("b", 0.9)]


def test_build_uses_the_cutoffs_and_records_them(tmp_path, monkeypatch):
    align = {"default": -1.0, "bpcc_daily": 0.0}
    _with_align(monkeypatch, align)
    m = build("fixture_align", tmp_path, encoder=FakeEncoder())
    rows = [r for s in SPLITS for r in read_jsonl(tmp_path / "processed" / f"{s}.jsonl")]
    assert rows and all(r["align_score"] >= 0.0 for r in rows)
    assert m["counts"]["after_align"]["all"] < m["counts"]["after_reject"]["all"]
    assert m["thresholds"]["align"] == align


def test_build_refuses_an_undecided_cutoff_before_loading(tmp_path, monkeypatch):
    _with_align(monkeypatch, {"default": -1.0, "bpcc_daily": scales.UNDECIDED})
    with pytest.raises(ValueError, match="bpcc_daily"):
        build("fixture_align", tmp_path, encoder=FakeEncoder())
    assert not any(tmp_path.iterdir())
    build("fixture_align", tmp_path, encoder=FakeEncoder(), stop_after="align")  # needs no cutoff


def test_review1_reads_the_same_samanantar_rows_whatever_the_tm_size(monkeypatch):
    asked = []
    monkeypatch.setattr("src.data.build.load_bpcc", lambda *a: [])
    monkeypatch.setattr("src.data.build.load_samanantar", lambda n, root: asked.append(n) or [])
    _load(scales.SCALES["review1"], {})
    assert asked == [210_000]
