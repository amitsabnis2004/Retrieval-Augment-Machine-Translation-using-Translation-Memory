"""Train the gate on gate_train and choose it on gate_dev (SPEC-006). val is never opened.

    python -m src.gate.train --run <run>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from src.gate.features import FEATURES
from src.gate.gate import META_FILE, MODEL_FILE, QualityGate
from src.gate.labels import (LABELS_DIR, MARGINS, PREDICTIONS_DIR, chrf_stats, corpus_from_stats,
                             label, read_split)

MODELS = ("logistic", "boosting")  # in order of preference on a tie
THRESHOLDS = tuple(i / 100 for i in range(5, 100, 5))
GRID_FILE = "grid.csv"
RUNS_DIR = Path("runs")


def new_model(name: str):
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    from sklearn.ensemble import GradientBoostingClassifier

    return GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42)


def select(grid: list[dict]) -> dict:
    """Highest gate_dev chrF++; on a tie the higher threshold, then logistic regression,
    then the smaller margin."""
    return max(grid, key=lambda r: (r["gate_dev_chrfpp"], r["threshold"],
                                    -MODELS.index(r["model"]), -r["margin"]))


def _weights(name: str, model) -> dict[str, float]:
    """Logistic: coefficients on standardized features. Boosting: importances."""
    values = model[-1].coef_[0] if name == "logistic" else model.feature_importances_
    return {f: float(v) for f, v in zip(FEATURES, values)}


def _labels(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def train(run: str, labels_dir: Path = LABELS_DIR, predictions_dir: Path = PREDICTIONS_DIR,
          runs_dir: Path = RUNS_DIR) -> dict:
    """Saves the chosen gate and grid.csv under <runs_dir>/<run>/gate/ and returns a summary."""
    folder = Path(runs_dir) / run / "gate"
    for name in (MODEL_FILE, META_FILE, GRID_FILE):
        if (folder / name).exists():
            raise FileExistsError(f"{folder / name} exists; move the old gate away first")

    train_rows = [r for r in _labels(Path(labels_dir) / run / "gate_train.jsonl") if r["usable"]]
    dev_labels = _labels(Path(labels_dir) / run / "gate_dev.jsonl")
    dev = read_split(Path(predictions_dir) / run / "gate_dev", ("adapter_none", "retrieved"))
    retrieved, fallback = dev["retrieved"], dev["adapter_none"]
    if [(r["id"], r["usable"]) for r in dev_labels] != [(r["id"], r["accepted"]) for r in retrieved]:
        raise ValueError("gate_dev labels do not match the predictions; "
                         "run python -m src.gate.labels again")
    if not train_rows:
        raise ValueError("gate_train has no usable row")

    references = [r["reference"] for r in retrieved]
    stats_with = chrf_stats([r["output"] for r in retrieved], references)
    stats_without = chrf_stats([r["output"] for r in fallback], references)
    usable = [i for i, r in enumerate(retrieved) if r["accepted"]]
    x = np.array([r["features"] for r in train_rows], dtype=float)

    grid, fitted, skipped = [], {}, []
    for margin in MARGINS:
        y = np.array([label(r, margin) for r in train_rows])
        if len(set(y.tolist())) < 2:
            skipped.append(margin)
            print(f"margin {margin}: every gate_train label is {y[0]}; skipped", file=sys.stderr)
            continue
        for name in MODELS:
            model = fitted[name, margin] = new_model(name).fit(x, y)
            # One sentence at a time through the gate, so the choice is what run time will do.
            gate = QualityGate(model, 0.0)
            probability = np.full(len(retrieved), -1.0)  # unusable rows never reach a threshold
            for i in usable:
                probability[i] = gate.decide(retrieved[i]["source_text"],
                                             retrieved[i]["matches"]).probability
            for threshold in THRESHOLDS:
                use = probability >= threshold
                grid.append({
                    "model": name, "margin": margin, "threshold": threshold,
                    "gate_dev_chrfpp": corpus_from_stats(
                        np.where(use[:, None], stats_with, stats_without)),
                    "used": int(use.sum()),
                })
    if not grid:
        raise ValueError("gate_train labels have one class for every margin; nothing to train")

    best = select(grid)
    model = fitted[best["model"], best["margin"]]
    uses = "never" if not best["used"] else "always" if best["used"] == len(usable) else "sometimes"
    weights = _weights(best["model"], model)
    QualityGate(model, best["threshold"]).save(folder, {
        "adapter_run": run, "margin": best["margin"], "model": best["model"],
        "gate_dev_chrfpp": best["gate_dev_chrfpp"], "uses_example": uses, "weights": weights,
    })
    with (folder / GRID_FILE).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)
    return {**best, "uses_example": uses, "gate_train_rows": len(train_rows),
            "gate_dev_usable": len(usable), "skipped_margins": skipped, "weights": weights,
            "gate": str(folder)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.gate.train")
    parser.add_argument("--run", required=True)
    parser.add_argument("--labels", type=Path, default=LABELS_DIR)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    args = parser.parse_args(argv)
    try:
        result = train(args.run, args.labels, args.predictions, args.runs)
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(result, indent=2))
    if result["uses_example"] != "sometimes":
        print(f"The chosen gate {result['uses_example']} uses the example on gate_dev: "
              "report it as such, not as a working gate.", file=sys.stderr)


if __name__ == "__main__":
    main()
