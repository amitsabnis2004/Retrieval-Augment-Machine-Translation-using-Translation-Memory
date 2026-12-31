---
name: ramt-implement
description: Use when building, testing, debugging or code-reviewing RAMT application code (retriever, TM repository, context builder, translation service, FastAPI, Next.js frontend) against a spec.
---

# RAMT Implement

**Needs an `approved` spec** (see ramt-spec). Without one, stop and write it. For corpus or index work also use ramt-data; for training, ramt-train; for scoring, ramt-evaluate.

## Steps

1. Read the spec and `plan.md`, set `status: in-progress`.
2. Test first (superpowers:test-driven-development), at least one test per `AC`.
3. Build to the diagrams in `diagrams/code/`.
4. Review against the checklist below, then record evidence in `results.md` (superpowers:verification-before-completion).

## Where things live

| Diagram class | Folder |
|---|---|
| `EmbeddingService` | `src/embeddings/` |
| `TranslationMemoryRepository`, index build | `src/tm_indexer/` |
| `SemanticRetriever` | `src/retriever/` |
| `ContextBuilder`, `TranslationService`, `OutputPostprocessor` | `src/models/` |
| `QualityGate` | `src/gate/` |
| `EvaluationService` | `src/evaluation/` |
| `TranslationController` (FastAPI) | `src/app/` |
| Next.js frontend | `frontend/` |

Record fields follow `er-diagram-diagram6.uml`; method names follow `class-diagram-diagram7.uml` in Python snake_case. If the code needs to differ, change the spec and the diagram, don't drift.

## Testing

- Unit tests use tiny fixtures and fake encoders and models, so they run on a laptop without downloads.
- Tests that load real weights are marked `slow` and run before a spec is `done`.
- Always cover: no match above threshold (baseline fallback), empty input, over-length input, entities and numbers surviving a round trip, Kannada Unicode intact on Windows (`encoding="utf-8"` on every file read and write).

## Review checklist

- Every `AC` has a passing check; nothing from the non-goals was built.
- Thresholds, top-k, model names and paths come from config, not literals.
- The baseline path and the RAMT path share preprocessing and decoding settings, so comparisons are fair.
- Interfaces match section 5 of the spec.
- `git check-ignore -v` shows no new source or test file is ignored.
