"""The real retriever, translator and gate (SPEC-003, 005, 006), for RAMT_COMPONENTS=real.

RAMT_RUN names the run folder under runs/. RAMT_DEVICE is cuda (default) or cpu, for the
translator. Start from the repo root. Importing this module
does not load torch, faiss or a model.
"""
import os
from pathlib import Path

from src.app.contracts import Components

TM_DIR = Path("data/tm_store")
RUNS_DIR = Path("runs")


def real_components() -> Components:
    run = os.environ.get("RAMT_RUN", "").strip()
    if not run:
        raise ValueError("RAMT_RUN is not set. Set it to a run folder name under runs/.")
    folder = RUNS_DIR / run
    if not folder.is_dir():
        raise FileNotFoundError(f"RAMT_RUN={run!r}: there is no run folder {folder.resolve()}")

    device = os.environ.get("RAMT_DEVICE", "").strip() or "cuda"
    if device not in ("cuda", "cpu"):
        raise ValueError(f"RAMT_DEVICE={device!r} is not supported; use 'cuda' or 'cpu'")

    # Both must be set before faiss, torch or a Hugging Face library is imported.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("HF_HOME", "D:\\hf-cache")
    from src.gate.gate import load_gate
    from src.models.translation import TranslationService
    from src.retriever.retriever import SemanticRetriever

    # LaBSE stays on the CPU: the GPU is for the translator.
    retriever = SemanticRetriever.load(TM_DIR, device="cpu")
    translator = TranslationService.load(folder / "adapter", device=device)
    # Without gate files this is the fixed threshold. Either gate takes one example at most.
    return Components(retriever, load_gate(folder / "gate", run), translator)
