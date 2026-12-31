"""FastAPI service of SPEC-008. Run: python -m uvicorn src.app.main:app --port 8000"""
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.app.contracts import Components, GateDecision
from src.app.real import real_components
from src.app.request_log import RequestLog
from src.app.schemas import HealthResponse, MatchOut, TranslateRequest, TranslateResponse
from src.app.stubs import stub_components

log = logging.getLogger(__name__)

# The page on this computer, under both of its names. A browser treats them as different sites.
FRONTEND_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]
RETRIEVAL_WARNING = "Retrieval failed, so the sentence was translated without examples."


def create_app(load: Callable[[], Components],
               log_path: Path | None = Path("data/app/requests.db")) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.components = load()
        except Exception:
            log.exception("Models could not be loaded")
        yield

    app = FastAPI(title="RAMT", lifespan=lifespan)
    app.state.components = None
    app.add_middleware(CORSMiddleware, allow_origins=FRONTEND_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    request_log = None if log_path is None else RequestLog(log_path)
    gpu = threading.Lock()  # one GPU: translator calls must not overlap

    @app.get("/health")
    def health() -> HealthResponse:
        loaded = app.state.components is not None
        return HealthResponse(status="ok" if loaded else "unavailable", models_loaded=loaded)

    @app.post("/translate")
    def translate(request: TranslateRequest) -> TranslateResponse:
        parts = app.state.components
        if parts is None:
            raise HTTPException(503, "Models are not loaded")
        started = time.perf_counter()
        text = request.source_text

        warning = None
        try:
            matches = parts.retriever.search(text)
            decision = parts.gate.decide(text, matches)
        except Exception:
            log.exception("Retrieval failed")
            matches, decision = [], GateDecision(False, None, [])
            warning = RETRIEVAL_WARNING

        selected = decision.selected if decision.use_context else []
        with gpu:
            # Inside the lock: fitting shares the translator's placeholder queue.
            selected = parts.translator.fitting(text, selected)
            used = bool(selected)
            translated = parts.translator.translate(text, selected)
        baseline = None
        if not used:
            baseline = translated
        elif request.compare_baseline:
            with gpu:
                baseline = parts.translator.translate(text, [])

        accepted = {m["entry_id"] for m in selected}
        records = [{**m, "accepted": m["entry_id"] in accepted} for m in matches]
        response = TranslateResponse(
            request_id=str(uuid.uuid4()),
            translated_text=translated,
            baseline_text=baseline if request.compare_baseline else None,
            used_retrieval=used,
            gate_probability=decision.probability,
            matches=[MatchOut.model_validate(record) for record in records],
            latency_ms=(time.perf_counter() - started) * 1000,
            warning=warning)

        if request_log is not None:
            try:
                request_log.write(response.request_id, text, baseline,
                                  translated if used else None, used, records)
            except Exception:
                log.exception("Request %s could not be logged", response.request_id)
        return response

    return app


def loader_from_env() -> Callable[[], Components]:
    name = os.environ.get("RAMT_COMPONENTS", "stub")
    if name == "stub":
        return stub_components
    if name == "real":
        return real_components
    raise ValueError(f"RAMT_COMPONENTS={name!r} is not supported; use 'stub' or 'real'")


app = create_app(loader_from_env())
