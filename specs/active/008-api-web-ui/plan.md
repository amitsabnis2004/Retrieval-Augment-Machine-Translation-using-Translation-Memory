# API and Web Interface Implementation Plan

> **For agentic workers:** use superpowers:subagent-driven-development, with the agents named per task. Steps use checkbox syntax.

**Goal:** a FastAPI service and one web page that translate English to Kannada and show which examples were used.

**Architecture:** `create_app` takes its parts (retriever, gate, translator, request log) from a loader function, so tests and early UI work use stubs and the real parts plug in later without changing the API.

**Tech Stack:** Python 3.11, FastAPI, pydantic, sqlite3, httpx (tests); Next.js for the page.

**Spec:** `specs/active/008-api-web-ui/spec.md`

## Global Constraints

- `source_text` is 1 to 1,000 characters after stripping; otherwise 422. Models not loaded: 503.
- Until SPEC-006, the gate accepts candidates with `dense_score` >= 0.75, best 3 at most, and `gate_probability` is null.
- No model, GPU or network in tests. Do not commit; the user decides when.
- Review 1 covers AC-1 to AC-4; AC-5 is Review 2.

## Delegation

| Task | Agent |
|---|---|
| 1, 2 | `ramt-worker`, now |
| 3 | `ramt-worker`, after the SPEC-001 rerun frees the laptop |
| 4 | `ramt-worker`, once SPEC-003 and SPEC-005 exist |

## Review Focus

- Retrieval raises an error: baseline translation, `used_retrieval` false, `warning` set, status 200 (Task 2).
- The gate accepts nothing: the translator gets an empty list, and matches are still returned with `accepted` false (Task 2).
- Whitespace-only input: 422, not an empty translation (Task 2).
- Two requests at once: translator calls never overlap, since there is one GPU (Task 2).
- The request log cannot be written: the user still gets the translation (Task 2).

---

### Task 1: Contracts, threshold gate and stubs

**Files:** create `src/app/__init__.py`, `src/app/schemas.py`, `src/app/contracts.py`, `src/app/gate.py`, `src/app/stubs.py`, `tests/app/__init__.py`, `tests/app/test_gate.py`.

**Produces:**
- `contracts.py`, `typing.Protocol`s matching the other specs: `Retriever.search(text: str, k: int = 5, domain: str | None = None) -> list[dict]` (SPEC-003 fields); `Gate.decide(text: str, matches: list[dict]) -> GateDecision` with dataclass `GateDecision(use_context: bool, probability: float | None, selected: list[dict])`; `Translator.translate(text: str, matches: list[dict] = []) -> str` (empty list = baseline). Dataclass `Components(retriever, gate, translator)`.
- `schemas.py`: `TranslateRequest`, `MatchOut`, `TranslateResponse`, `HealthResponse` with exactly the fields of spec section 5.
- `gate.py`: `ThresholdGate(threshold: float = 0.75, max_examples: int = 3)`.
- `stubs.py`: `StubRetriever`, `StubTranslator`, `stub_components() -> Components`. Stub output is clearly marked as a stub, in Kannada script, and differs with and without examples.

- [x] Tests: 0.75 is accepted and 0.7499 is not; at most 3 selected, in the given order; no candidates gives `use_context` false and probability None.

### Task 2: API and request log

**Files:** create `src/app/main.py`, `src/app/request_log.py`, `tests/app/test_api.py`, `tests/app/test_request_log.py`; add `httpx` to `requirements.txt` under Testing.

**Produces:**
- `create_app(load: Callable[[], Components], log_path: Path | None = Path("data/app/requests.db")) -> FastAPI`. `load` runs once at startup; if it raises, the app still starts, `/health` reports `models_loaded` false and `/translate` returns 503. CORS allows `http://localhost:3000` only.
- `app` object chosen by env `RAMT_COMPONENTS` (`stub` is the only value for now; anything else fails with a clear message). Run: `python -m uvicorn src.app.main:app --port 8000`.
- `RequestLog(path)`: tables `translation_request` and `retrieval_match` with the columns of `er-diagram-diagram6.uml`; `similarity_score` = `dense_score`, `tm_entry_id` = `entry_id`; `ramt_output` null when no example was used; `baseline_output` null when it was not computed.
- `baseline_text` is filled only when `compare_baseline` is true; without examples it equals `translated_text` and is not translated twice.

- [x] Tests: exact response field set (AC-1); each section 6 case and each Review Focus line; log rows for a used and a skipped request.
- [x] Start the real server with stubs, call `/health` and `/translate` once over HTTP, then stop it.

### Task 3: Web page (AC-3, AC-4)

**Files:** `frontend/` (Next.js, TypeScript, one page).

- [x] Add stub triggers so each state can be reached: input containing "skip" returns only matches below the threshold, "nomatch" returns none, "fail" makes retrieval raise. Stubs only; never in the real components.
- [x] Input box with a character count, translate button, compare-baseline switch; the Kannada result; "examples used" or "examples skipped"; the examples with scores; loading, error, warning and no-match states. Kannada font: Noto Sans Kannada, served locally.
- [x] Browser check of each state against the stub API; screenshots for `results.md`.

### Task 4: Real components

- Since 2026-12-24 `translate(text, [])` is the trained model without an example, not the untuned model. The page's "baseline" text must say so.
- [x] Add `RAMT_COMPONENTS=real`: `SemanticRetriever` (SPEC-003), `TranslationService` (SPEC-005), `load_gate` (SPEC-006), which falls back to `ThresholdGate(0.75, 1)`. One example at most in Review 1. The run folder comes from env `RAMT_RUN`.
- [x] Add `fitting(text, matches) -> list[dict]` to the `Translator` protocol and call it on the gate's selection. Call it inside the GPU lock: it shares the placeholder queue with `translate`. An example the model cannot take is not `accepted`, and `used_retrieval` is false if none is left. Test it with a stub.
- [x] Repeat the browser check with real translations; write `results.md`.
