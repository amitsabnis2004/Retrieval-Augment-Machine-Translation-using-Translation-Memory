# RAMT Progress Report

Updated after every piece of progress. Newest log entry first. Spec status lives in `specs/README.md`; detailed results in each spec's `results.md`.

## Current state (2026-12-31)

| Area | State |
|---|---|
| Environment | Done. Python 3.11 venv, CUDA on RTX 5060, IndicTrans2 and LaBSE downloaded to `D:\hf-cache` |
| SPEC-001 Context injection spike | **Done** and archived: examples go into the source text (option A). Its fallback, the untuned model, was replaced by the trained model on 2026-12-24 |
| SPEC-002 Data and TM | In progress: Tasks 1 to 8 done. Samanantar and MASSIVE dropped after two hand checks; real build done, all criteria pass except AC-5 (wrong pairs); accepted for Review 1 with that failure on record |
| SPEC-008 | **Review 1 scope done:** API and web page work with the real model, retriever and gate |
| SPEC-004 | **Review 1 scope done:** AC-1 to AC-4 met |
| SPEC-003 | In progress: works on the real translation memory; CPU latency left |
| SPEC-005 | **Review 1 scope done** (AC-1, AC-4): model trained (`lora-r2`). It is better than the untuned model, but examples do not help it |
| SPEC-006 | **Review 1 scope done:** first gate trained. It beats always using examples and ties with never using them |
| SPEC-007 | Draft (Review 2) |
| SPEC-009 | Built on `review-1`: the app runs with Docker, without a GPU (`setup.md`). Left: a test on a second computer (AC-2) |
| Review 1 date | About 2026-12-31 (3 weeks from 2026-12-10) |

## Waiting on the user

- [x] SPEC-001: choose the held-out set (chose A: Samanantar)
- [x] SPEC-001: spot-check 50 rows (29 yes: fails the 40 bar)
- [x] SPEC-001: decide how to proceed after the spot-check (option 1)
- [x] SPEC-002: review and approve (approved 2026-12-10)
- [x] SPEC-002: IN22 access (granted 2026-12-10)
- [x] SPEC-001: corrected option A rerun chosen
- [x] SPEC-002: quote-cleaning rule approved
- [x] SPEC-002 Task 7: `data/checks/threshold.csv` marked (2026-12-24): 0.75 fails
- [x] SPEC-002: cutoff per source and a 90,000-pair TM approved (2026-12-24)
- [x] SPEC-002: `data/checks/recheck.csv` marked (2026-12-24): Samanantar and MASSIVE fail
- [x] SPEC-006: train the gate as a Review 1 prototype although examples do not help (2026-12-31)
- [x] SPEC-005: one retraining on nearly all rows, and the trained model as fallback if it wins again (2026-12-24)
- [x] SPEC-002 AC-5 failed (12 of 100 TM pairs and 5 of 100 test pairs wrong): data accepted for Review 1, AC-5 stays recorded as failed (2026-12-24)
- [x] SPEC-002 and SPEC-005: TM 60,000, train 22,000, a close example scores 0.65 or higher (2026-12-24)
- [x] SPEC-001 AC-4: option A approved (2026-12-24)
- [x] Fallback when the gate says no: the untuned model (2026-12-24; replaced the same day by the trained model without an example)
- [x] SPEC-005 and SPEC-006: approved (2026-12-24)
- [x] SPEC-005 and SPEC-006: plans accepted (2026-12-24): one example per sentence, train on examples scoring 0.75 or higher
- [x] SPEC-005: placeholder fix approved (2026-12-24)
- [ ] SPEC-009: share the two model files, and have a teammate test `setup.md` on another computer
- [ ] Agree a smaller Review 1 scope
- [x] Review 1 date (about 2026-12-31)

## SPEC-001 tasks

| Task | State | Result |
|---|---|---|
| 1 Shared helpers | Done | `load`, `translate`, `chrfpp`, `bootstrap_diff`; tests pass |
| 2 Tokenization (AC-1) | Done | Native Kannada: 0.90% unknown on the source side; Devanagari 4.45%. Use native script |
| 3 Data and examples | Done | Pool 50,000, train 5,000, 0 leaks; only 7 FLORES dev rows have a close example, so held-out switched to 200 Samanantar pairs (score 0.75 or higher) |
| 4 Baseline (AC-2) | Done | chrF++ 36.74 on 200 held-out pairs |
| 5 Option A (AC-3) | Done, passes | Corrected rerun, 600 rows: close − random +1.31 [+0.49, +2.14]. Not significantly better than no example or the untuned model |
| 6 Option B | Not needed | A passed |
| 7 Decision (AC-4) | Done | Option A; untuned model as fallback (changed to the trained model on 2026-12-24) |

## Log

### 2026-12-31
- Fixed: opened as `http://127.0.0.1:3000`, the page said "No answer from the translation API", because the service accepted only `http://localhost:3000`. Both addresses work now; all others are still refused.
- **SPEC-009: the app runs with Docker, without a GPU.** From a fresh clone and the two model files, 61 of 61 `val` sentences give the same translation and gate decision as the saved GPU results, in about 1 s each. All steps are in `setup.md`. Still to do: a test on a second computer.
- SPEC-009 approved by Amit: run the app on other computers with Docker, on `review-1` only. Measured first: without a GPU the whole system takes about 1 s per sentence and gives the same result on 26 of 26 sentences.
- **SPEC-005 AC-4 passes with the final model:** with the training switched off, 50 of 50 sentences are identical to a separately loaded untuned model. The Review 1 scope of SPEC-005 is done.
- **Base model with the TM measured:** 29.09 chrF++ against 55.03 without it. The untuned model translates the example along with the sentence, so it cannot use examples in this form. The trained model loses only 1.78. The README now compares both models with and without the TM.
- Documentation checked against the result files: all README numbers match. The README now has full steps to run the web page and to rebuild everything; outdated status lines in this file, `specs/README.md` and the SPEC-005 results are corrected.
- **The prototype works end to end.** The web page translates with the real model, retriever and gate; 61 checked sentences match the evaluation files exactly. Start commands and demo sentences: `specs/active/008-api-web-ui/results.md`.
- **SPEC-006: the first learned gate is trained and scored.** On 2,000 `val` sentences it scores 57.36: the same as never using an example (0.00 [−0.01, +0.01]) and better than always using one (+1.78 [+1.42, +2.15]). It uses an example in only 21 sentences. Before training, a perfect choice had 0.77 points of room on `gate_dev`, below the 1 point the stop rule asks for, so a large gain was not possible.
- SPEC-004: real BERTScore run done: 88.46 for the untuned model, 89.28 for the Review 1 system.

### 2026-12-24
- **SPEC-005 `lora-r2`: the pass rule is missed again** (retrieved against random +0.99 [−0.33, +2.34] on 142 sentences), so tuning stops for Review 1. The trained model without an example is best: 57.36 against 55.03 untuned (+2.34 [+1.95, +2.72]). It is now used whenever no example is used. A perfect gate would add 0.93 on `val`. Decision needed: what the gate shows in Review 1.
- SPEC-005: Amit approved one retraining (`lora-r2`) with the examples the retriever really finds, and a conditional fallback change.
- **SPEC-005 Task 4: the pass rule is not met.** On 142 `val` sentences with a close example, retrieved beats random by +1.98 [−0.71, +4.59], not significant. On all 2,000, the trained model without an example is best (56.60, untuned 55.03, +1.57 [+1.21, +1.91]) and examples lower it to 52.38. Gate work waits for Amit's decision. Details: `specs/active/005-context-lora/results.md`.
- README brought up to date; it is now updated together with this file.
- SPEC-005 Task 3: an Opus agent reviewed the training inputs, two small defects were fixed, both trial runs passed, and the Review 1 model is trained (4,692 rows, 3 epochs, validation loss 1.534 to 1.451). The four-way comparison on `val` is running.
- SPEC-003 Task 3: matches for 20 `val` sentences read; about 18% of sentences have an example at 0.65 or higher, 7.5% at 0.75.
- SPEC-002 Task 8: the Review 1 data is built (TM 60,000, train 22,000). No overlaps, recall@10 0.990. **AC-5 fails:** the Opus marker rejects 12 of 100 TM pairs (limit 5) and 5 of 100 test pairs (limit 3). They are translation mistakes in the human sources, not unrelated sentences. Amit accepted the data for Review 1 with the failure on record; SPEC-005 training steps started.
- The Opus marker was tested on 100 pairs Amit had already marked: they agree on 79 (kappa 0.46), and the agent is slightly stricter (29 wrong against 24). Sheets it marks are reported as model-marked.
- Amit approved the new Review 1 sizes (TM 60,000, train 22,000) and 0.65 as the score of a close training example. The light build was started.
- Amit asked that further check sheets be marked by a separate Opus agent. They will be reported as model-marked.
- SPEC-002 Task 7: Amit marked the second sheet and **all three groups fail** (Samanantar 13 of 40 and 9 of 40 wrong, MASSIVE 6 of 20). Both sources are dropped by the approved rule. That leaves 97,464 human-translated pairs, too few for the 90,000-pair TM, and only about 8% of sentences get an example at 0.75 or higher. Samanantar would have added almost nothing for these sentences (9.8% to 10.4%). New sizes need Amit's approval.
- SPEC-002: Amit approved a cutoff per source and a 90,000-pair TM for Review 1. Built and tested; the build refuses to run until the Samanantar and MASSIVE cutoffs are decided from `data/checks/recheck.csv`.
- SPEC-002 Task 7: Amit marked the threshold sheet and **0.75 fails**: 19 of 100 pairs above it are wrong (limit 5). Raising it to 0.80 will not help, because Samanantar was already filtered with the same score; 24% of its marked pairs are wrong, against 4% for the human-translated ILCI, Wiki and Daily. A 100-pair follow-up sheet by source is ready. Details: `specs/active/002-data-translation-memory/results.md`.
- SPEC-005 Tasks 2 to 4 and SPEC-006 Tasks 2 and 3: all code done and reviewed, tested on made-up data. A short GPU check of the training code used 3.8 GB, against 7.6 GB in SPEC-001. No real results yet.
- SPEC-005 Tasks 2 to 4 and SPEC-006 Tasks 2 and 3: code started on made-up data while Amit marks the threshold sheet. The real runs need the SPEC-002 build.
- SPEC-005 placeholder fix approved by Amit and built: sentences with long numbers, dates or links now keep them in 40 of 53 real cases (17 before) and 12 of 12 hand-written ones. These sentences (0.9%) always use the untuned model without an example. 233 tests pass.
- SPEC-005 Task 1 done and reviewed: context builder and translation service. Without an example the output is identical to the untuned model's (50 of 50). **Finding:** long numbers, dates and links are sometimes lost, also by the untuned model, because the toolkit does not recognise how the model writes its placeholders. It concerns 0.9% of pairs and does not affect the SPEC-001 result. A fix is proposed in `specs/active/005-context-lora/results.md`.
- SPEC-006 Task 1 done and reviewed: the gate code decides in under 0.25 ms per sentence (limit 10 ms), measured with stand-in models; 39 tests pass. It is not trained yet: that needs the SPEC-005 predictions.
- SPEC-005 and SPEC-006 plans accepted by Amit. Task 1 of each started (context builder and translation service; gate features and `QualityGate`).
- SPEC-005 and SPEC-006 approved by Amit; Review 1 plans written, awaiting review. Measured on 3,000 pairs: one example fits the 256-token limit 98% of the time, two 80%, three 46%. The Review 1 plans therefore use one example per sentence and move adaptive top-k to Review 2.
- SPEC-008 Task 3 done and reviewed: the web page works against the API with stand-in parts and shows whether examples were used, skipped or not found. Checked in Edge at laptop and phone width; 30 API tests pass. The Kannada shown is still placeholder text.
- SPEC-001 **done** and archived. Amit approved option A, and the untuned model (adapter off) as the fallback when no example is used. The SPEC-005 and SPEC-006 drafts now say the same, and SPEC-006 section 3 carries the literature findings. Both are still drafts awaiting approval.
- SPEC-001 Task 5: the corrected rerun **passes**. On 600 held-out rows close − random is +1.31 [+0.49, +2.14]; recomputed separately with the same result, no leakage found. Limits: close is not significantly better than no example (+0.57 [−0.22, +1.30]) or than the untuned model (−0.22 [−1.15, +0.74]). Room for a perfect gate: +1.14 over the best fixed policy with the trained model as fallback, +2.57 with the untuned model.
- SPEC-006 literature review written (`specs/active/006-quality-gate/literature.md`): learned per-sentence selection already exists (He et al. 2010; Li et al. 2026), so the general idea cannot be claimed as new. No study of our exact setting was found in a limited search. The file has a safe wording for the claim.
- SPEC-003 Tasks 1 and 2 done and reviewed: retriever with six signals and equal-weight reranking (AC-1 and AC-2 covered by tests). Task 3 needs the real translation memory. All 147 tests pass.
- SPEC-002 NFC rule approved by Amit and built: corrects 25,544 of 330,235 pairs (7.7%); IDs and the threshold sheet are unaffected; 100 pipeline, API and evaluation tests pass.
- SPEC-004 Tasks 1 and 2 done and reviewed: score and compare commands, 35 tests pass, and they reproduce the SPEC-001 scores exactly on the same text. Finding: 14 of 200 Samanantar references use two-character Kannada vowel signs (not NFC). Only the real BERTScore run is left for Review 1 (needs the GPU). SPEC-006 literature review started.
- SPEC-008 Tasks 1 and 2 done and reviewed: the API runs with stand-in parts (`/health`, `/translate`, request log, fallbacks); 23 tests pass and a live check returned valid Kannada. SPEC-003 plan written, Tasks 1 and 2 started.
- SPEC-003, 004 and 008 approved by Amit, with the review suggestions written into each spec. Plans written for 004 and 008; their first tasks started (CPU only). Next: 003 and the SPEC-006 literature review.
- SPEC-002 Task 7: the light build finished without a crash (GPU 3.5 GB). 330,235 Review 1 pairs scored; 295,560 (89.5%) at 0.75 or higher, 270,244 at 0.80. By source at 0.75: wiki 97.6%, samanantar 91.7%, massive 87.7%, ilci 82.0%, daily 77.3%. Threshold sheet ready for marking: `data/checks/threshold.csv` (200 pairs). Fixed a FLORES archive path bug that stopped the last step; 40 tests pass.
- SPEC-001: corrected option A rerun started (design fixed in the change log on 2026-12-10).
- Blocker: the SPEC-002 Task 7 build never finished, so there is no threshold sheet. The laptop rebooted unexpectedly twice on 2026-12-10 (one logged blue screen, code 0x20001, HYPERVISOR_ERROR); no unexpected reboot logged since.
- Added `python -m src.data.build --light`: GPU batch 32 instead of 256, a 2 s rest every 5,000 pairs, progress saved so a crash loses at most one chunk. 38 tests pass. Not yet run on real data.
- SPEC-001 passed its time box (2026-12-15) with the option A rerun not started. Review 1 is about a week away.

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
