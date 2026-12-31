"""Choose between the saved translations with each policy (SPEC-006). No model or GPU.

    python -m src.gate.policies --run <run> --split val

Writes data/predictions/<run>/<split>/policy_<name>.jsonl and policies.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.gate.gate import QualityGate, load_gate
from src.gate.labels import (PREDICTIONS_DIR, chrf_stats, corpus_from_stats, read_split,
                             sentence_scores)

POLICIES = ("never", "always", "dense", "rules", "learned", "perfect")
SPLITS = ("val",)  # gate_dev chooses the dense threshold, so it is never scored here
DENSE_THRESHOLDS = tuple(i / 100 for i in range(50, 96))
RULES_DENSE = 0.75
SUMMARY_FILE = "policies.json"
RUNS_DIR = Path("runs")


def _passes(row: dict, threshold: float) -> bool:
    return row["accepted"] and row["matches"][0]["dense_score"] >= threshold


def dense_threshold(fallback: list[dict], retrieved: list[dict]) -> float:
    """The threshold with the highest corpus chrF++; on a tie the higher one."""
    references = [r["reference"] for r in retrieved]
    stats_with = chrf_stats([r["output"] for r in retrieved], references)
    stats_without = chrf_stats([r["output"] for r in fallback], references)

    def score(threshold: float) -> float:
        use = np.array([_passes(r, threshold) for r in retrieved])
        return corpus_from_stats(np.where(use[:, None], stats_with, stats_without))

    return max(DENSE_THRESHOLDS, key=lambda t: (score(t), t))


def _rules(row: dict) -> bool:
    if not _passes(row, RULES_DENSE):
        return False
    first = row["matches"][0]
    return first["number_match"] == 1 and first["name_match"] == 1


def build(run: str, split: str, predictions_dir: Path = PREDICTIONS_DIR,
          runs_dir: Path = RUNS_DIR) -> dict:
    """One predictions file per policy; `accepted` says whether the policy took the example."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r} is not allowed; use one of {', '.join(SPLITS)}")
    folder = Path(predictions_dir) / run / split
    paths = {name: folder / f"policy_{name}.jsonl" for name in POLICIES}
    for path in [*paths.values(), folder / SUMMARY_FILE]:
        if path.exists():
            raise FileExistsError(f"{path} already exists; move it away to build again")
    gate_folder = Path(runs_dir) / run / "gate"
    gate = load_gate(gate_folder, run)
    if not isinstance(gate, QualityGate):
        raise FileNotFoundError(f"no gate in {gate_folder}; run python -m src.gate.train --run {run}")

    names = ("adapter_none", "retrieved")
    dev = read_split(Path(predictions_dir) / run / "gate_dev", names)
    threshold = dense_threshold(dev["adapter_none"], dev["retrieved"])
    data = read_split(folder, names)
    fallback, retrieved = data["adapter_none"], data["retrieved"]
    without, with_ = sentence_scores(fallback), sentence_scores(retrieved)

    # Which rows take the example. A row whose example was not used never does.
    use = {
        "never": [False] * len(retrieved),
        "always": [r["accepted"] for r in retrieved],
        "dense": [_passes(r, threshold) for r in retrieved],
        "rules": [_rules(r) for r in retrieved],
        "learned": [r["accepted"] and gate.decide(r["source_text"], r["matches"]).use_context
                    for r in retrieved],
        "perfect": [r["accepted"] and a > b for r, a, b in zip(retrieved, with_, without)],
    }
    summary = {}
    for name, path in paths.items():
        rows = [{"id": r["id"], "source_text": r["source_text"], "reference": r["reference"],
                 "output": (r if take else base)["output"], "matches": r["matches"],
                 "accepted": take}
                for r, base, take in zip(retrieved, fallback, use[name])]
        with path.open("x", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        references = [r["reference"] for r in rows]
        summary[name] = {
            "file": str(path),
            "chrfpp": corpus_from_stats(chrf_stats([r["output"] for r in rows], references)),
            "example_share": sum(use[name]) / len(rows),
            "worse_than_fallback_share": sum(
                take and a < b for take, a, b in zip(use[name], with_, without)) / len(rows),
        }
    result = {"run": run, "split": split, "rows": len(retrieved), "dense_threshold": threshold,
              "gate_threshold": gate.threshold, "policies": summary}
    (folder / SUMMARY_FILE).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.gate.policies")
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    args = parser.parse_args(argv)
    try:
        result = build(args.run, args.split, args.predictions, args.runs)
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
