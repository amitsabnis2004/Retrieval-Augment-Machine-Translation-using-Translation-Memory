# RAMT Progress Report

Updated after every piece of progress. Newest log entry first. Spec status lives in `specs/README.md`; detailed results in each spec's `results.md`.

## Current state (2026-12-10)

| Area | State |
|---|---|
| Environment | Done. Python 3.11 venv, CUDA on RTX 5060, IndicTrans2 and LaBSE downloaded to `D:\hf-cache` |
| SPEC-001 Context injection spike | In progress: Tasks 1 to 4 done (baseline chrF++ 36.74); Task 5 option A in progress |
| SPEC-002 Data and TM | In progress: Tasks 1 to 6 done and reviewed; Task 7 (threshold sheet) next |
| SPEC-003 to 008 | Drafts, awaiting approval |
| Review 1 date | About 2026-12-31 (3 weeks from 2026-12-10) |

## Waiting on the user

- [x] SPEC-001: choose the held-out set (chose A: Samanantar)
- [x] SPEC-001: spot-check 50 rows (29 yes: fails the 40 bar)
- [x] SPEC-001: decide how to proceed after the spot-check (option 1)
- [x] SPEC-002: review and approve (approved 2026-12-10)
- [x] SPEC-002: IN22 access (granted 2026-12-10)
- [x] SPEC-001: corrected option A rerun chosen
- [x] SPEC-002: quote-cleaning rule approved
- [ ] SPEC-002 Task 7: mark the threshold sheet (200 pairs) when it is ready
- [x] Review 1 date (about 2026-12-31)

## SPEC-001 tasks

| Task | State | Result |
|---|---|---|
| 1 Shared helpers | Done | `load`, `translate`, `chrfpp`, `bootstrap_diff`; tests pass |
| 2 Tokenization (AC-1) | Done | Native Kannada: 0.90% unknown on the source side; Devanagari 4.45%. Use native script |
| 3 Data and examples | Done | Pool 50,000, train 5,000, 0 leaks; only 7 FLORES dev rows have a close example, so held-out switched to 200 Samanantar pairs (score 0.75 or higher) |
| 4 Baseline (AC-2) | Done | chrF++ 36.74 on 200 held-out pairs |
| 5 Option A (AC-3) | Run done, fails as run | close − random +0.72 [−0.75, +2.36]; data bug found (stray quotes) |
| 6 Option B | Only if A fails | |
| 7 Decision (AC-4) | Not started | Time box ends 2026-12-15 |

## Log

### 2026-12-21
- Environment check (Smart App Control restrictions lifted by Amit): every package in `requirements.txt` imports, torch 2.11.0+cu128 sees the RTX 5060, `pip check` clean, 38 tests pass. Caches moved to D: via user env vars: `HF_HOME=D:\hf-cache`, `PIP_CACHE_DIR=D:\pip-cache` (3.4 GB moved from C:), `TORCH_HOME=D:\torch-cache`, `NLTK_DATA=D:\nltk_data`, npm cache `D:\npm-cache`. Downloaded NLTK wordnet/omw-1.4/punkt (METEOR needed wordnet; it was missing).
- Windows pins removed (Amit): pandas 2.2.3 → 3.1.2, faiss-cpu 1.9.0 → 1.16.1, lxml 5.3.0 → 6.2.1; added `peft<1.0` (peft 1.0 drops transformers 4.49). torch kept at 2.11.0+cu128, setuptools < 82 for torch. `pip check` clean, CUDA works, 38 tests pass.

### 2026-12-10
- IN22 access granted (IN22-Gen 1,024, IN22-Conv 1,503 sentences). Decisions (Amit): one corrected rerun of option A, design fixed in the SPEC-001 change log before running (quote cleaning; 5,000 new training rows all with examples ≥ 0.75, 10% given none; held-out enlarged to 600; pass rule unchanged). SPEC-002 quote rule approved (repairs 3.5% of Samanantar pairs, drops 3%). Running: quote rule + threshold sheet (SPEC-002 Task 7), then the option A rerun.
- SPEC-001 Task 5 result: option A fails the rule as run. close 35.15, random 34.43, none 36.39 (untuned 36.74); close − random +0.72 [−0.75, +2.36], not significant. Found a data bug: Samanantar CSV-escaped quotes (59 training references) make the model emit stray quotes when given an example; removing quotes gives close − random +0.92 [−0.24, +2.34], still not significant. Decision needed: corrected rerun of A or move to option B.
- SPEC-002 Tasks 1 to 5 done, 24 tests pass: text filters, source loaders (BPCC Kannada rows: wiki 32,193, daily 8,489, ilci 76,539, massive 16,478), LaBSE alignment, dedupe/leak/split, TM store and HNSW index (recall@10 0.99 on random vectors). IN22-Gen and IN22-Conv are gated: Amit must request access.
- SPEC-002 Task 6 done: `python -m src.data.build --scale fixture|review1|review2`; 30 tests pass; fixture rebuilds are byte-identical (JSONL, index; database content). Opus review of Tasks 4 to 6 done: no leakage path, deterministic; fixed 4 bugs that would have hit the real build (OpenMP crash when faiss and torch load together, review2 running out of RAM in alignment scoring, IN22 column names, misleading error). 33 tests pass. Ready for the review1 build once IN22 access and the threshold check are done.
- SPEC-002 approved by Amit; BPCC terms accepted. Implementation plan written (`specs/active/002-data-translation-memory/plan.md`, 8 tasks), waiting for Amit's review.
- SPEC-001 Task 5: examples that do not fit whole are now dropped, not cut (Amit). 5,000-row option A training and held-out scoring (close, random, none) started.
- SPEC-002 reviewed with Amit and revised (draft, awaiting approval). Decisions: in-domain val/test with FLORES-200 and IN22 out-of-domain (A); `domain` = `general` for Review 1 (B); add BPCC-H Wiki, Daily, ILCI and MASSIVE now (C, licences checked on the BPCC page); Amit builds every spec for Review 1 (D). Also: Review 1 and Review 2 scales, LaBSE alignment filter, numeric filters.
- SPEC-001 Task 5: Opus review found no blocking issues. 32-row overfit PASS: chrF++ 97.61 with close examples (needs 90), 95.27 with none, 47 s on the GPU. Shows the pipeline learns; whether the model uses examples is decided by close vs random after the 5,000-row run. Open choice: drop examples that do not fit whole (2.8% of training rows).
- Review 1 date set: about 2026-12-31. After the spike (ends 2026-12-15) about two weeks remain for 002, 003, 004, a small 005 run, the first gate (006) and the API and page (008), so 002 approval is now urgent.
- SPEC-001 Task 5 (option A) stage 1 done: input builder, training script, 17 tests pass. Decoded inputs: native Kannada example, no unknown tokens, query never cut; 3.5M of 215M parameters train (LoRA); 3-step smoke run uses 2.6 GB GPU. Opus review of inputs and labels running, then the 32-row overfit check.
- SPEC-001 Task 5 (option A) started.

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
