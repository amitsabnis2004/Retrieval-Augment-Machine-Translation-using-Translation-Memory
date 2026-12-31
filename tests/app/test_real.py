"""The real loader of plan Task 4, with fake load functions: no model, index or torch."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.app.main import loader_from_env


@pytest.fixture
def loads(monkeypatch, tmp_path):
    """Real mode in an empty folder with one run; records what would be loaded."""
    calls = []

    def fake(module, name, function):
        value = function if name == "load_gate" else SimpleNamespace(load=function)
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{name: value}))

    fake("src.retriever.retriever", "SemanticRetriever",
         lambda *args, **kwargs: calls.append(("retriever", args, kwargs)) or "retriever")
    fake("src.models.translation", "TranslationService",
         lambda *args, **kwargs: calls.append(("translator", args, kwargs)) or "translator")
    fake("src.gate.gate", "load_gate",
         lambda *args, **kwargs: calls.append(("gate", args, kwargs)) or "gate")
    (tmp_path / "runs" / "run-1").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAMT_COMPONENTS", "real")
    monkeypatch.setenv("RAMT_RUN", "run-1")
    monkeypatch.delenv("RAMT_DEVICE", raising=False)
    return calls


def test_real_components_are_loaded_from_the_run_folder(loads):
    load = loader_from_env()
    assert loads == []  # nothing is loaded before the app starts
    parts = load()
    assert (parts.retriever, parts.gate, parts.translator) == ("retriever", "gate", "translator")
    run = Path("runs") / "run-1"
    assert loads == [
        ("retriever", (Path("data/tm_store"),), {"device": "cpu"}),
        ("translator", (run / "adapter",), {"device": "cuda"}),
        ("gate", (run / "gate", "run-1"), {}),
    ]


def test_the_translator_can_run_on_the_cpu(loads, monkeypatch):
    monkeypatch.setenv("RAMT_DEVICE", "cpu")
    loader_from_env()()
    assert loads[1][2] == {"device": "cpu"}


def test_an_unknown_device_is_refused(loads, monkeypatch):
    monkeypatch.setenv("RAMT_DEVICE", "gpu")
    with pytest.raises(ValueError, match="RAMT_DEVICE"):
        loader_from_env()()
    assert loads == []


def test_run_name_missing(loads, monkeypatch):
    monkeypatch.delenv("RAMT_RUN")
    with pytest.raises(ValueError, match="RAMT_RUN"):
        loader_from_env()()
    assert loads == []


def test_run_folder_missing(loads, monkeypatch):
    monkeypatch.setenv("RAMT_RUN", "no-such-run")
    with pytest.raises(FileNotFoundError, match="no-such-run"):
        loader_from_env()()
    assert loads == []


def test_stub_app_imports_no_model_library():
    code = ("import sys, src.app.main; "
            "print([m for m in ('torch', 'faiss', 'transformers', 'joblib') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).parents[2], env={"SYSTEMROOT": "C:\\Windows"})
    assert out.stdout.strip() == "[]"
