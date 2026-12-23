---
id: SPEC-008
title: API and web interface
type: component
status: in-progress
owner: Sujit Lakshman B
depends_on: [SPEC-003, SPEC-005]
created: 2026-12-07
---

## 1. Problem
There is no way to use or demonstrate the system.

## 2. Goal and non-goals
**Goal:** enter English, see Kannada, the examples considered and whether they were used.
**Non-goals:** accounts, mobile app, cloud deployment.

## 3. Background
`sequence-diagram-diagram5.uml`, `deployment-diagram-diagram8.uml`, `class-diagram-diagram7.uml`.

## 4. Approach
FastAPI loads the models once at startup; a one-page Next.js frontend calls it. Build first against a stub translator so it does not wait for SPEC-005. The gate (SPEC-006) is plugged in when ready; until then a fixed threshold decides.

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| In | `POST /translate` | `source_text: str, compare_baseline: bool` | UI |
| Out | Response | `request_id, translated_text, baseline_text or null, used_retrieval, gate_probability or null, matches: [source_text, target_text, dense_score, rank, accepted], latency_ms, warning or null` | UI, 007 |
| Out | `GET /health` | `status, models_loaded` | Demo |

Requests are logged as in the ER diagram's request and match tables.

## 6. Behaviour and edge cases
Empty or over 1,000 character input returns 422. Models not loaded returns 503. Retrieval failure falls back to baseline and says so in `warning`. The input is translated as one sentence; it is not split. The UI shows loading, error and no-match states.

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | `/translate` returns the fields in section 5 | API tests with stub |
| AC-2 | Section 6 cases behave as written | API tests |
| AC-3 | UI shows translation, examples, scores and used or skipped | Browser test |
| AC-4 | Kannada displays correctly | Browser check |
| AC-5 | Median latency measured and recorded on the demo machine | Benchmark |

## 9. Constraints, risks, open questions
- The demo runs on Amit's laptop (RTX 5060, 8 GB).
- Sentence splitting is left for Review 2.

## Change log
| Date | Change | Approved by |
|---|---|---|
| 2026-12-24 | Approved, with: demo on Amit's laptop; one sentence per request for Review 1; `warning` field added, needed by section 6 | Amit A Sabnis |
