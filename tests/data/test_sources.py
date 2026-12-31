import pytest
import json
from pathlib import Path

from src.data.sources import load_bpcc, load_eval_texts
from src.data.text import normalize

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "data"
META = json.loads((FIX / "injected.json").read_text(encoding="utf-8"))


def test_bpcc_reads_fixture():
    rows = list(load_bpcc("daily", root=FIX))
    assert len(rows) == META["good_rows"] == 995
    for r in rows:
        assert set(r) == {"source_text", "target_text", "corpus_source"}
        assert r["corpus_source"] == "bpcc_daily"


def test_bpcc_bad_row_skipped():
    stats = {}
    rows = list(load_bpcc("daily", root=FIX, stats=stats))
    assert stats["bad_rows"] == 3
    pairs = {(r["source_text"], r["target_text"]) for r in rows}
    assert len(META["rows_after_malformed"]) == 3
    for after in META["rows_after_malformed"]:
        assert (after["src"], after["tgt"]) in pairs


def test_eval_texts_fixture():
    texts = load_eval_texts(root=FIX)
    sentences = META["eval_sentences"]["flores_dev"] + META["eval_sentences"]["in22"]
    assert len(sentences) == 10
    for s in sentences:
        assert normalize(s["en"]) in texts
        assert normalize(s["kn"]) in texts


def test_in22_column_names():
    from src.data.sources import _in22_column
    import pytest

    assert _in22_column(["id", "eng_Latn", "kan_Knda"], "kan_Knda", "r") == "kan_Knda"
    assert _in22_column(["id", "sentence_eng_Latn"], "eng_Latn", "r") == "sentence_eng_Latn"
    with pytest.raises(ValueError, match="columns are"):
        _in22_column(["id", "sentence"], "kan_Knda", "r")


@pytest.mark.parametrize("prefix", ["", "./"])
def test_ensure_flores_reads_either_member_prefix(tmp_path, prefix):
    # The real archive stores its members as "./flores200_dataset/...".
    import io
    import tarfile

    from src.data.sources import FLORES_FILES, ensure_flores

    with tarfile.open(tmp_path / "flores200_dataset.tar.gz", "w:gz") as tar:
        for m in FLORES_FILES:
            data = f"text of {m}\n".encode("utf-8")
            info = tarfile.TarInfo(prefix + m)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    ensure_flores(tmp_path)
    for m in FLORES_FILES:
        assert (tmp_path / m).read_text(encoding="utf-8") == f"text of {m}\n"
