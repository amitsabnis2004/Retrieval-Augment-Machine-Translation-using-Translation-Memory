"""QualityGate: a classifier and a probability threshold, with saving and loading (SPEC-006)."""
import json
import logging
from pathlib import Path

import joblib

from src.app.contracts import GateDecision
from src.app.gate import ThresholdGate
from src.gate.features import FEATURES, features

MODEL_FILE, META_FILE = "gate.joblib", "gate.json"
META_KEYS = ("adapter_run", "margin", "model", "gate_dev_chrfpp")
log = logging.getLogger(__name__)


class QualityGate:
    def __init__(self, model, threshold: float):
        """model: a fitted scikit-learn classifier with predict_proba and classes_ [0, 1]."""
        classes = getattr(model, "classes_", None)
        if classes is None or list(classes) != [0, 1]:
            raise ValueError(f"The gate model must have classes_ [0, 1], not {classes}.")
        self.model = model
        self.threshold = threshold

    def decide(self, text: str, matches: list[dict]) -> GateDecision:
        if not matches:
            return GateDecision(False, None, [])
        probability = float(self.model.predict_proba([features(text, matches)])[0][1])
        use = probability >= self.threshold
        return GateDecision(use, probability, matches[:1] if use else [])

    def save(self, folder: Path, meta: dict) -> None:
        """Writes gate.joblib and gate.json; features and threshold are taken from this gate."""
        missing = [key for key in META_KEYS if key not in meta]
        if missing:
            raise ValueError(f"Gate meta is missing: {', '.join(missing)}")
        folder = Path(folder)
        model_path, meta_path = folder / MODEL_FILE, folder / META_FILE
        for path in (model_path, meta_path):
            if path.exists():
                raise FileExistsError(f"{path} exists. Save to another folder or move the old gate away.")
        folder.mkdir(parents=True, exist_ok=True)
        record = {**meta, "features": list(FEATURES), "threshold": float(self.threshold)}
        text = json.dumps(record, indent=2)
        joblib.dump(self.model, model_path)
        meta_path.write_text(text, encoding="utf-8")


def load_gate(folder: Path, adapter_run: str) -> QualityGate | ThresholdGate:
    """The saved gate, or the fixed threshold with a warning if a gate file is missing.

    Loading a joblib file can run code, so pass only folders of our own runs.
    """
    folder = Path(folder)
    model_path, meta_path = folder / MODEL_FILE, folder / META_FILE
    missing = [str(path) for path in (model_path, meta_path) if not path.is_file()]
    if missing:
        log.warning("Gate file missing (%s); using the fixed threshold 0.75.", ", ".join(missing))
        return ThresholdGate(0.75, 1)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    retrain = "Retrain it with: python -m src.gate.train --run <run>"
    if meta["adapter_run"] != adapter_run:
        raise ValueError(f"The gate in {folder} was trained for adapter run {meta['adapter_run']}, "
                         f"not {adapter_run}. {retrain}")
    if meta["features"] != list(FEATURES):
        raise ValueError(f"The gate in {folder} has features {meta['features']}, "
                         f"the code has {list(FEATURES)}. {retrain}")
    return QualityGate(joblib.load(model_path), meta["threshold"])
