import csv
import json

from src.data.build import build
from src.data.check_sheets import count_sheet, make_ac5_sheets, make_threshold_sheet
from tests.fakes import FakeEncoder

WIDE = {"low": (-1.0, 0.0), "high": (0.0, 1.0)}


def read(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_threshold_sheet_and_count(tmp_path):
    build("fixture", tmp_path, encoder=FakeEncoder(), stop_after="align")
    info = make_threshold_sheet("fixture", tmp_path, bands=WIDE, n=10)
    assert info["sampled"] == {"low": 10, "high": 10}
    sheet = tmp_path / "checks" / "threshold.csv"
    assert sheet.read_bytes().startswith(b"\xef\xbb\xbf")
    rows = read(sheet)
    assert len(rows) == 20 and list(rows[0]) == ["id", "source_text", "target_text", "aligned"]
    key = json.loads((tmp_path / "checks" / "threshold_key.json").read_text(encoding="utf-8"))
    assert {r["id"] for r in rows} == set(key)
    assert {v["band"] for v in key.values()} == {"low", "high"}
    assert all(-1.0 <= v["score"] < 0.0 for v in key.values() if v["band"] == "low")
    assert count_sheet(sheet)["overall"] == {"yes": 0, "no": 0, "blank": 20}
    # fill a copy: low ones 0, high ones 1 except two left blank
    filled = tmp_path / "checks" / "filled.csv"
    blanks = 0
    with filled.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source_text", "target_text", "aligned"])
        for r in rows:
            if key[r["id"]]["band"] == "low":
                v = "0"
            elif blanks < 2:
                v, blanks = "", blanks + 1
            else:
                v = "1"
            w.writerow([r["id"], r["source_text"], r["target_text"], v])
    c = count_sheet(filled)
    assert c["low"] == {"yes": 0, "no": 10, "blank": 0}
    assert c["high"] == {"yes": 8, "no": 0, "blank": 2}
    assert c["overall"] == {"yes": 8, "no": 10, "blank": 2}


def test_ac5_sheets(tmp_path):
    build("fixture", tmp_path, encoder=FakeEncoder())
    sizes = make_ac5_sheets(tmp_path, n=15)
    assert sizes == {"ac5_tm": 15, "ac5_test": 15}
    test_ids = {json.loads(line)["id"] for line in
                (tmp_path / "processed" / "test.jsonl").read_text(encoding="utf-8").splitlines()}
    assert {r["id"] for r in read(tmp_path / "checks" / "ac5_test.csv")} <= test_ids
    assert len(read(tmp_path / "checks" / "ac5_tm.csv")) == 15
    assert count_sheet(tmp_path / "checks" / "ac5_tm.csv")["overall"]["blank"] == 15
