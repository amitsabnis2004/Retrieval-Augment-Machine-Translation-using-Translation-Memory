# RAMT Progress Report

Updated after every piece of progress. Newest log entry first. Spec status lives in `specs/README.md`; detailed results in each spec's `results.md`.

## Current state (2026-12-08)

| Area | State |
|---|---|
| Environment | Done. Python 3.11 venv, CUDA on RTX 5060, IndicTrans2 and LaBSE downloaded to `D:\hf-cache` |
| SPEC-001 Context injection spike | In progress: Tasks 1 to 3 done, held-out set decision pending |
| SPEC-002 to 008 | Drafts, awaiting approval |
| Review 1 date | Not known yet |

## Waiting on the user

- [ ] SPEC-001: choose the held-out set (Samanantar pairs proposed instead of FLORES dev)
- [ ] SPEC-001: spot-check the held-out examples
- [ ] SPEC-002: review and approve so the team can start data work
- [ ] Review 1 date

## SPEC-001 tasks

| Task | State | Result |
|---|---|---|
| 1 Shared helpers | Done | `load`, `translate`, `chrfpp`, `bootstrap_diff`; tests pass |
| 2 Tokenization (AC-1) | Done | Native Kannada: 0.90% unknown on the source side; Devanagari 4.45%. Use native script |
| 3 Data and examples | Done, user step open | Pool 50,000, train 5,000, 0 leaks; only 7 FLORES dev rows have a close example |
| 4 Baseline (AC-2) | Not started | Needs the held-out set |
| 5 Option A (AC-3) | Not started | |
| 6 Option B | Only if A fails | |
| 7 Decision (AC-4) | Not started | Time box ends 2026-12-15 |

## Log

### 2026-12-08
- SPEC-001 Task 3: Samanantar pool and training rows built with LaBSE neighbours; no leakage. FLORES dev cannot supply 200 close examples; proposed 200 held-out Samanantar pairs (score at least 0.75) with a 50-row spot-check.
- SPEC-001 Task 2: tokenization measured; the example will be given in native Kannada. Diagrams to be updated later.
- SPEC-001 Task 1: shared spike helpers and tests.
- SPEC-001 approved by Amit.
- Pinned `transformers==4.49.0` (newer versions break IndicTrans2 generation). Hugging Face cache moved to `D:\hf-cache`.

### Before 2026-12-08
- Spec-driven workflow, skills and agents set up; specs 001 to 008 drafted; Review 1 and Review 2 plan written.
- Windows environment fixed with Smart App Control on: pinned wheels and a pure-Python IndicTransToolkit in `third_party/`.

## Open follow-ups

- Update `diagrams/code/` for native Kannada context, FLORES-200 as evaluation only, the quality gate and the corrections table.
- Trim outdated sections of `AGENTS.md`.
