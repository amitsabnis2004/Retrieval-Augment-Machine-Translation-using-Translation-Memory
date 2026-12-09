# RAMT Progress Report

Updated after every piece of progress. Newest log entry first. Spec status lives in `specs/README.md`; detailed results in each spec's `results.md`.

## Current state (2026-12-09)

| Area | State |
|---|---|
| Environment | Done. Python 3.11 venv, CUDA on RTX 5060, IndicTrans2 and LaBSE downloaded to `D:\hf-cache` |
| SPEC-001 Context injection spike | In progress: Tasks 1 to 4 done (baseline chrF++ 36.74); next Task 5, option A |
| SPEC-002 to 008 | Drafts, awaiting approval |
| Review 1 date | Not known yet |

## Waiting on the user

- [x] SPEC-001: choose the held-out set (chose A: Samanantar)
- [x] SPEC-001: spot-check 50 rows (29 yes: fails the 40 bar)
- [x] SPEC-001: decide how to proceed after the spot-check (option 1)
- [ ] SPEC-002: review and approve so the team can start data work
- [ ] Review 1 date

## SPEC-001 tasks

| Task | State | Result |
|---|---|---|
| 1 Shared helpers | Done | `load`, `translate`, `chrfpp`, `bootstrap_diff`; tests pass |
| 2 Tokenization (AC-1) | Done | Native Kannada: 0.90% unknown on the source side; Devanagari 4.45%. Use native script |
| 3 Data and examples | Done | Pool 50,000, train 5,000, 0 leaks; only 7 FLORES dev rows have a close example, so held-out switched to 200 Samanantar pairs (score 0.75 or higher) |
| 4 Baseline (AC-2) | Done | chrF++ 36.74 on 200 held-out pairs |
| 5 Option A (AC-3) | Not started | |
| 6 Option B | Only if A fails | |
| 7 Decision (AC-4) | Not started | Time box ends 2026-12-15 |

## Log

### 2026-12-09
- SPEC-001 Task 4 (AC-2) done: untuned baseline chrF++ 36.74 on the 200 held-out pairs (39.68 on the 29 marked useful, 37.36 on the 21 not useful). Low absolute score comes from noisy mined Samanantar references; paired comparisons stay valid.
- Decision (Amit): option 1. Keep the 200 held-out rows; the 40-of-50 bar is dropped and the marks become a split in the AC-3 analysis. Recorded in the SPEC-001 change log.
- SPEC-001 spot-check: 29 of 50 judged useful, FAIL against the 40 bar. A higher LaBSE cutoff or a word-overlap filter does not raise the rate (about 55% at every level). Evidence for the learned gate (SPEC-006). Decided: option 1 (see above).

### 2026-12-08
- SPEC-001 held-out set built: 200 Samanantar pairs (score median 0.81), disjoint from pool and training; 11 tests pass. Waiting on the 50-row spot-check.
- Decision (Amit): held-out set changed from FLORES-200 dev to 200 Samanantar pairs disjoint from pool and training, example score 0.75 or higher, 50 spot-checked. Recorded in the SPEC-001 change log. FLORES stays for final evaluation.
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
