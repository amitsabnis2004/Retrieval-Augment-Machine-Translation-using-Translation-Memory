# Context Injection Spike Implementation Plan

> **For agentic workers:** use superpowers:subagent-driven-development, with the agents named per task. Steps use checkbox syntax.

**Goal:** decide how a retrieved example reaches IndicTrans2.

**Architecture:** throwaway scripts in `spikes/001/` that measure tokenization, score the untuned model, then try option A (source concatenation) and, if A fails, option B (decoder prefix) with the same data and metric.

**Tech Stack:** Python 3.11, transformers 4.49.0, peft, IndicTransToolkit, sentence-transformers (LaBSE), faiss-cpu, sacrebleu, pytest.

**Spec:** `specs/archive/001-context-injection-spike/spec.md`

## Global Constraints

- Time box: 7 days, ending 2026-12-15. At the limit, report what is known.
- Model `ai4bharat/indictrans2-en-indic-dist-200M`; `src_lang="eng_Latn"`, `tgt_lang="kan_Knda"`; `num_beams=5`, `max_length=256` for every comparison.
- LoRA `r=16`, `alpha=32`; `seed=42`.
- Metric: chrF++ = `sacrebleu.metrics.CHRF(word_order=2)`.
- Run with `.venv\Scripts\python.exe`; `HF_HOME=D:\hf-cache`; `encoding="utf-8"` everywhere.
- One GPU job at a time. All outputs go to `spikes/001/out/` (not committed).
- Do not commit; the user decides when.

## Delegation

| Task | Agent |
|---|---|
| 1, 2, 3, 5, 6 code | `ramt-worker` |
| Long runs and test runs | `ramt-runner` |
| Review before first training run; any `ESCALATE:` | `ramt-solver` |
| 7 decision | Main session |

## Review Focus

- Example plus query longer than 256 tokens: the example is cut, never the query (Task 5 test).
- Numbers and `<ID1>` placeholders: the example's placeholders must not collide with the query's (Task 5 test).
- Example identical to the reference: excluded from pool and training retrieval (Task 3 test).
- Option B output still containing the prefix: only newly generated tokens are decoded (Task 6 test).
- Empty example: output equals the baseline (Task 5 test).

---

### Task 1: Shared helpers

**Files:** Create `spikes/001/common.py`, `spikes/001/test_spike.py`; modify `.gitignore` (add `spikes/*/out/`).

**Produces:**
- `load() -> tuple[model, tokenizer, IndicProcessor]` (fp16, CUDA)
- `translate(model, tok, ip, texts: list[str], batch_size: int = 16) -> list[str]`
- `chrfpp(hyps: list[str], refs: list[str]) -> float`
- `bootstrap_diff(hyps_a, hyps_b, refs, n: int = 1000, seed: int = 42) -> tuple[float, float, float]` (a minus b, then 95% low and high)

- [x] Write tests: `chrfpp(["ರೈತ"], ["ರೈತ"]) == 100`; `bootstrap_diff(x, x, r) == (0, 0, 0)`.
- [x] Run `.venv\Scripts\python.exe -m pytest spikes/001 -q`; expect import failure.
- [x] Implement; run again; expect pass.

### Task 2: Tokenization check (AC-1)

**Files:** Create `spikes/001/tokens.py`.

**Consumes:** `load()`. **Produces:** `out/tokens.json` with, for each of {native Kannada, Devanagari-mapped} × {source side, target side}: `unk_rate`, `roundtrip_cer`.

- [x] Use 200 Kannada sentences from FLORES-200 dev (`https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`, `dev/kan_Knda.dev` and `dev/eng_Latn.dev`; extract into `out/flores/`).
- [x] Source side uses `tok.src_spm` and `tok.src_encoder`; target side `tok.tgt_spm` and `tok.tgt_encoder`. Devanagari mapping uses `UnicodeIndicTransliterator.transliterate(text, "kn", "hi")`; map back before round-trip error.
- [x] `unk_rate` = pieces missing from that side's encoder / all pieces. `roundtrip_cer` = character edit distance / reference length.
- [x] Run; paste the four cells into `results.md` under `AC-1`.

### Task 3: Data and examples

**Files:** Create `spikes/001/data.py`; add test.

**Produces** (JSONL rows `{id, src, ref, ex_src, ex_tgt, score}`):
`out/train.jsonl` (5,000 rows), `out/review.jsonl` (candidates for the held-out set).

- [x] Stream `ai4bharat/samanantar`, config `kn`: 50,000 pairs as the example pool, a further 5,000 as training pairs, no shared normalized English text.
- [x] Encode English with `sentence-transformers/LaBSE`, normalized; exact inner-product search; take the best neighbour.
- [x] Test: `retrieve` never returns a pool row whose normalized English or Kannada equals the query's or reference's.
- [x] Write `review.jsonl` for the FLORES-200 dev sentences, highest score first. (Only 7 of 997 score 0.7 or higher: see `results.md`, Task 3.)
- [x] ~~User step: mark 200 FLORES rows~~ Replaced (spec change log 2026-12-08): FLORES dev has only 7 close examples.
- [x] `python data.py heldout`: stream on past the pool and training rows, take 5,000 more pairs (same filters, disjoint from pool and training), retrieve from the pool, keep score ≥ 0.75, sample 200 with seed 42. Write `out/heldout.jsonl`, `out/heldout_check.csv` (50 rows, empty `ok`), `out/heldout_manifest.json`.
- [x] Tests: `pick_heldout` keeps only score ≥ 0.75, returns 200, same result for the same seed; `assert_disjoint` raises on a shared normalized English or Kannada.
- [x] **User step:** mark `ok` 1 or 0 on the 50 rows of `heldout_check.csv`; `python data.py check` prints the count. Pass: 40 or more; otherwise raise the threshold and repeat.

### Task 4: Baseline (AC-2)

**Files:** Create `spikes/001/baseline.py`.

- [x] Translate the held-out English with `translate`; write `out/baseline.jsonl`; record chrF++ in `results.md` under `AC-2`.

### Task 5: Option A, source concatenation (AC-3)

**Files:** Create `spikes/001/option_a.py`, `spikes/001/train.py`; add tests.

**Produces:**
- `build_source(src: str, ex_src: str, ex_tgt: str, ip, tok, max_len: int = 256) -> str`: tag pair, example English, ` ### `, example Kannada in native script (AC-1: Devanagari loses short e/o on the source side), ` ### `, query. Empty example returns the baseline string.
- `train.py --option A --n 32|5000 --epochs N --out out/A`: LoRA on `q_proj, k_proj, v_proj, out_proj` (confirm names with `model.named_modules()`), batch 16, lr 2e-4, bf16 autocast.

- [x] Tests: long example is truncated and the query survives whole; empty example equals baseline; placeholder IDs from example and query are distinct.
- [x] Decode three training inputs and paste them into `results.md`.
- [x] `ramt-solver` reviews inputs and labels before training.
- [x] Overfit 32 rows. Pass: chrF++ on those 32 with close examples ≥ 90. Fail: option A is rejected.
- [x] Train on 5,000 rows. Time the first 200 steps and report the estimate.
- [x] Score held-out with close, random (shuffled, seed 42) and no example. Record under `AC-3` with `bootstrap_diff(close, random)`.

### Task 6: Option B, decoder prefix (only if A is rejected)

**Files:** Create `spikes/001/option_b.py`; extend `train.py`; add tests.

**Produces:**
- `build_labels(ex_tgt: str, ref: str, tok, ip) -> tuple[list[int], list[int]]`: labels are example, separator ` ### `, reference, EOS; the second list is the loss mask copy with the example and separator set to -100.
- `translate_b(model, tok, ip, rows) -> list[str]`: forced `decoder_input_ids` = start token, example, separator; decode only tokens after the prefix.

- [ ] Tests: separator has no unknown token on the target side; prefix positions are -100; returned text contains no `###`.
- [ ] Same overfit, training and three-way scoring as Task 5.

### Task 7: Decision (AC-4)

- [x] Write the decision in `results.md`. An option passes if it overfits and close beats random with the 95% interval above 0.
- [ ] If A and B both fail, do not start option C: bring the result to the user and plan C or a backbone change.
- [x] Add the outcome to the spec change log; the user approves the decision.
