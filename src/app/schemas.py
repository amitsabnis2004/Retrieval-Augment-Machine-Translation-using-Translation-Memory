"""Request and response bodies of SPEC-008 section 5."""
from typing import Annotated

from pydantic import BaseModel, StringConstraints

SourceText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                              max_length=1000)]


class TranslateRequest(BaseModel):
    source_text: SourceText
    compare_baseline: bool = False


class MatchOut(BaseModel):
    source_text: str
    target_text: str
    dense_score: float
    rank: int
    accepted: bool


class TranslateResponse(BaseModel):
    request_id: str
    translated_text: str
    baseline_text: str | None
    used_retrieval: bool
    gate_probability: float | None
    matches: list[MatchOut]
    latency_ms: float
    warning: str | None


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
