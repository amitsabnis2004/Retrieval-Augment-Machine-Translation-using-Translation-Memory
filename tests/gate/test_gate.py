import json
import logging

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.app.contracts import GateDecision
from src.app.gate import ThresholdGate
from src.gate.features import FEATURES
from src.gate.gate import QualityGate, load_gate

META = {"adapter_run": "run-a", "margin": 2, "model": "logistic", "gate_dev_chrfpp": 51.5}


def match(dense=0.8, entry_id="a"):
    return {"entry_id": entry_id, "dense_score": dense, "lexical_overlap": 0.4,
            "number_match": 1.0, "name_match": 1.0, "length_ratio": 0.9}


def data():
    rng = np.random.default_rng(42)
    x = rng.random((200, len(FEATURES)))
    y = (x[:, 0] + rng.normal(0, 0.2, 200) > 0.5).astype(int)
    return x, y


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def boosting():
    return GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42)


class FixedModel:
    classes_ = np.array([0, 1])

    def __init__(self, probability):
        self.probability = probability
        self.calls = 0

    def predict_proba(self, x):
        self.calls += 1
        return np.array([[1 - self.probability, self.probability]] * len(x), dtype=np.float32)


@pytest.mark.parametrize("probability, used", [(0.5, True), (0.75, True), (0.25, False)])
def test_threshold_selects_only_the_first_match(probability, used):
    matches = [match(0.6, "first"), match(0.9, "second")]
    decision = QualityGate(FixedModel(probability), 0.5).decide("x", matches)
    assert isinstance(decision, GateDecision)
    assert decision.use_context is used
    assert decision.selected == (matches[:1] if used else [])
    assert type(decision.probability) is float
    assert decision.probability == probability


def test_no_matches_does_not_call_the_model():
    model = FixedModel(0.9)
    assert QualityGate(model, 0.5).decide("x", []) == GateDecision(False, None, [])
    assert model.calls == 0


def test_missing_signal_is_an_error_and_the_model_is_not_called():
    model = FixedModel(0.9)
    broken = match()
    del broken["name_match"]
    with pytest.raises(ValueError, match="name_match"):
        QualityGate(model, 0.5).decide("x", [broken])
    assert model.calls == 0


@pytest.mark.parametrize("labels", [[1, 2], ["no", "yes"]])
def test_wrong_classes_are_refused(labels):
    x, y = data()
    model = LogisticRegression().fit(x, np.array(labels)[y])
    with pytest.raises(ValueError, match="classes_"):
        QualityGate(model, 0.5)


@pytest.mark.parametrize("build", [logistic, boosting])
def test_save_then_load_gives_the_same_probabilities(tmp_path, build):
    x, y = data()
    gate = QualityGate(build().fit(x, y), 0.35)
    gate.save(tmp_path / "gate", META)
    loaded = load_gate(tmp_path / "gate", "run-a")
    assert isinstance(loaded, QualityGate)
    assert loaded.threshold == 0.35
    for dense in (0.1, 0.5, 0.8, 0.95):
        matches = [match(dense), match(0.7, "b")]
        assert loaded.decide("a short query", matches) == gate.decide("a short query", matches)
    meta = json.loads((tmp_path / "gate" / "gate.json").read_text(encoding="utf-8"))
    assert meta == {**META, "features": list(FEATURES), "threshold": 0.35}


def test_save_needs_the_adapter_run(tmp_path):
    meta = {k: v for k, v in META.items() if k != "adapter_run"}
    with pytest.raises(ValueError, match="adapter_run"):
        QualityGate(FixedModel(0.9), 0.5).save(tmp_path, meta)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("existing", ["gate.joblib", "gate.json"])
def test_save_does_not_overwrite(tmp_path, existing):
    (tmp_path / existing).write_bytes(b"old")
    with pytest.raises(FileExistsError, match="another folder"):
        QualityGate(FixedModel(0.9), 0.5).save(tmp_path, META)
    assert (tmp_path / existing).read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == [existing]


@pytest.mark.parametrize("remove", [["gate.joblib"], ["gate.json"], ["gate.joblib", "gate.json"]])
def test_missing_file_falls_back_to_the_fixed_threshold(tmp_path, caplog, remove):
    QualityGate(FixedModel(0.9), 0.5).save(tmp_path, META)
    for name in remove:
        (tmp_path / name).unlink()
    with caplog.at_level(logging.WARNING):
        gate = load_gate(tmp_path, "run-a")
    assert isinstance(gate, ThresholdGate)
    assert (gate.threshold, gate.max_examples) == (0.75, 1)
    assert remove[0] in caplog.text


def test_another_adapter_is_refused(tmp_path):
    QualityGate(FixedModel(0.9), 0.5).save(tmp_path, META)
    with pytest.raises(ValueError, match="run-a.*run-b.*src.gate.train"):
        load_gate(tmp_path, "run-b")


def test_another_feature_list_is_refused(tmp_path):
    QualityGate(FixedModel(0.9), 0.5).save(tmp_path, META)
    path = tmp_path / "gate.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["features"] = meta["features"][:-1]
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="features.*src.gate.train"):
        load_gate(tmp_path, "run-a")
