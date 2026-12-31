"""Gate labels and the room there is for a gate (SPEC-006 AC-2).

    python -m src.gate.labels --run <run>

The fallback is the trained model without an example (the adapter_none predictions). A row whose
example was not used (`accepted` false in the retrieved file) takes that output under every
policy, is not a training row, and counts in every corpus score.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.evaluation import metrics
from src.evaluation.score import load_predictions
from src.gate.features import features

SPLITS = {"gate_train": ("adapter_none", "retrieved"),
          "gate_dev": ("adapter_none", "retrieved", "untuned")}
MARGINS = (0, 2, 5)  # sentence chrF++
MIN_ROOM = 1.0  # corpus chrF++ on gate_dev
MIN_CLASS_SHARE = 0.05
PREDICTIONS_DIR = Path("data/predictions")
LABELS_DIR = Path("data/gate")


def _check_pair(rows: list[dict], other: list[dict], name: str) -> list[dict]:
    """`other` in the order of `rows`; the two must hold the same ids, sentences and references."""
    by_id = {r["id"]: r for r in other}
    ids = {r["id"] for r in rows}
    if ids != by_id.keys() or len(rows) != len(other):
        differing = sorted(ids ^ by_id.keys())[:5]
        raise ValueError(f"{name}: ids differ from the retrieved file, for example {differing}")
    out = [by_id[r["id"]] for r in rows]
    for a, b in zip(rows, out):
        for field in ("source_text", "reference"):
            if metrics.nfc([a[field]]) != metrics.nfc([b[field]]):
                raise ValueError(f"{name}: {field} differs for id {a['id']!r}")
    return out


def read_split(folder: Path, names: tuple[str, ...]) -> dict[str, list[dict]]:
    """The predictions files of one split, all in the order of the retrieved file."""
    folder = Path(folder)
    out = {"retrieved": load_predictions(folder / "retrieved.jsonl")}
    for name in names:
        if name != "retrieved":
            path = folder / f"{name}.jsonl"
            out[name] = _check_pair(out["retrieved"], load_predictions(path), str(path))
    return out


def sentence_scores(rows: list[dict]) -> list[float]:
    return [metrics.sentence_chrfpp(r["output"], r["reference"]) for r in rows]


def chrf_stats(outputs: list[str], references: list[str]) -> np.ndarray:
    """One row of n-gram counts per sentence. Summed rows give the corpus score, so the text
    is read once for a whole grid. Uses the private sacrebleu methods, as compare.py does."""
    refs = [metrics.nfc(references)]
    return np.array(metrics._CHRF._extract_corpus_statistics(metrics.nfc(outputs), refs))


def corpus_from_stats(stats: np.ndarray) -> float:
    return metrics._CHRF._compute_score_from_stats(stats.sum(axis=0).tolist()).score


def _corpus(rows: list[dict]) -> float:
    return metrics.chrfpp([r["output"] for r in rows], [r["reference"] for r in rows])


def headroom(with_rows: list[dict], without_rows: list[dict],
             unusable_rows: list[dict] | None = None) -> dict:
    """Corpus chrF++ of never, always and the perfect choice between two predictions.

    with_rows: the retrieved predictions. without_rows: the fallback. unusable_rows: the output
    of a row whose example was not used, if that is not the fallback (the adapter_none predictions).
    """
    without_rows = _check_pair(with_rows, without_rows, "fallback")
    unusable = without_rows if unusable_rows is None else _check_pair(with_rows, unusable_rows,
                                                                      "adapter_none")
    with_scores, without_scores = sentence_scores(with_rows), sentence_scores(without_rows)
    never, always, perfect = [], [], []
    counts = {"better": 0, "same": 0, "worse": 0}
    for row, base, other, a, b in zip(with_rows, without_rows, unusable, with_scores,
                                      without_scores):
        if not row["accepted"]:
            for chosen in (never, always, perfect):
                chosen.append(other)
            continue
        never.append(base)
        always.append(row)
        perfect.append(row if a > b else base)
        counts["better" if a > b else "worse" if a < b else "same"] += 1
    scores = {"never": _corpus(never), "always": _corpus(always), "perfect": _corpus(perfect)}
    return {"n": len(with_rows), "usable": sum(r["accepted"] for r in with_rows), **scores,
            "room": scores["perfect"] - max(scores["never"], scores["always"]), **counts}


def label_rows(fallback: list[dict], retrieved: list[dict]) -> list[dict]:
    without = sentence_scores(fallback)
    out = []
    for row, base_score in zip(retrieved, without):
        usable = row["accepted"]
        out.append({
            "id": row["id"],
            "features": features(row["source_text"], row["matches"]) if row["matches"] else None,
            "chrf_with": metrics.sentence_chrfpp(row["output"], row["reference"]) if usable
            else base_score,
            "chrf_without": base_score,
            "usable": usable,
        })
    return out


def label(row: dict, margin: float) -> int:
    return int(row["chrf_with"] - row["chrf_without"] > margin)


def _balance(rows: list[dict]) -> dict:
    usable = [r for r in rows if r["usable"]]
    out = {}
    for margin in MARGINS:
        positive = sum(label(r, margin) for r in usable)
        out[str(margin)] = {"positive": positive, "negative": len(usable) - positive,
                            "positive_share": positive / len(usable) if usable else None}
    return out


def _one_class(counts: dict) -> bool:
    total = counts["positive"] + counts["negative"]
    return not total or min(counts["positive"], counts["negative"]) < MIN_CLASS_SHARE * total


def build(run: str, predictions_dir: Path = PREDICTIONS_DIR, out_dir: Path = LABELS_DIR) -> dict:
    """Writes <out_dir>/<run>/<split>.jsonl and report.json, and returns the report."""
    # Read and check everything before writing anything.
    data = {split: read_split(Path(predictions_dir) / run / split, names)
            for split, names in SPLITS.items()}
    rows = {split: label_rows(d["adapter_none"], d["retrieved"]) for split, d in data.items()}
    dev = data["gate_dev"]
    room = {"adapter_none": headroom(dev["retrieved"], dev["adapter_none"]),
            "untuned": headroom(dev["retrieved"], dev["untuned"], dev["adapter_none"])}
    splits = {}
    for split, labelled in rows.items():
        usable = sum(r["usable"] for r in labelled)
        splits[split] = {"rows": len(labelled), "usable": usable,
                         "usable_share": usable / len(labelled), "labels": _balance(labelled)}
    stop = {
        "room_under_1": room["adapter_none"]["room"] < MIN_ROOM,
        "one_class_at_every_margin": all(_one_class(c)
                                         for c in splits["gate_train"]["labels"].values()),
    }
    stop["stop"] = any(stop.values())
    report = {"run": run, "splits": splits, "headroom_gate_dev": room, "stop": stop}

    folder = Path(out_dir) / run
    folder.mkdir(parents=True, exist_ok=True)
    for split, labelled in rows.items():
        (folder / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in labelled), encoding="utf-8")
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.gate.labels")
    parser.add_argument("--run", required=True)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--out", type=Path, default=LABELS_DIR)
    args = parser.parse_args(argv)
    try:
        report = build(args.run, args.predictions, args.out)
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(report, indent=2))
    if report["stop"]["stop"]:
        print("STOP (SPEC-006): bring these numbers to Amit before training the gate.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
