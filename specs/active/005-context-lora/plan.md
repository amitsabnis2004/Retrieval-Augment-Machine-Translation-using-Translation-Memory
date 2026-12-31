# Context-aware LoRA Implementation Plan (Review 1)

> **For agentic workers:** use superpowers:subagent-driven-development, with the agents named per task. Steps use checkbox syntax.

**Goal:** a LoRA adapter trained with retrieved examples, and the translation service the gate and the API call.

**Architecture:** `ContextBuilder` turns a sentence and its matches into the model input and reports which matches fit. `TranslationService` holds one model with the adapter attached: adapter on when an example is used, off otherwise. Retrieval for every split is done once and saved, so training, scoring and SPEC-006 use the same examples.

**Tech Stack:** Python 3.11, transformers 4.49.0, peft < 1.0, torch cu128, IndicTransToolkit from `third_party/`.

**Spec:** `specs/active/005-context-lora/spec.md`. Working reference code: `spikes/001/option_a.py`, `spikes/001/train.py` (copy the logic, do not import from `spikes/`).

## Global Constraints

- Review 1 covers AC-1 and AC-4. AC-2 and AC-3 are Review 2; Review 1 reports them on `val` only, as preliminary. Do not read `test`, FLORES-200 or IN22.
- Input: `eng_Latn kan_Knda {en} ### {kn, native script} ### {query}`, at most 256 tokens. An example that does not fit whole is dropped, never cut.
- **One example per sentence in Review 1.** Measured on 3,000 pairs: one random example fits 98% of the time, two 80%, three 46%. The builder accepts a list, so Review 2 can use more.
- A sentence with a placeholder (`ContextBuilder.has_placeholder`) never gets an example or the adapter, in any system, and is never a training row.
- Run commands with `PYTHONHASHSEED=0`: the toolkit numbers several placeholders in an order that otherwise changes between runs.
- No example used: the trained model translates alone (until `lora-r2`: the untuned model). A sentence with a placeholder always goes to the untuned model. The adapter is never merged into the weights.
- LoRA r 16, alpha 32, dropout 0.05 on `q_proj, k_proj, v_proj, out_proj`; lr 2e-4; 3 epochs; effective batch 16; beams 5; max length 256; seed 42.
- One GPU job at a time, below-normal priority. Training peaked at 7.6 of 8 GB in SPEC-001, so use micro-batches of 8 with 2 accumulation steps.
- Unit tests use fakes: no model, GPU or network. Tests with real weights are marked `slow`.
- Sentences and predictions stay under `data/` (ignored). Add `runs/*/adapter/` and `data/predictions/` to `.gitignore`.
- Nothing in the settings or the training mix changes after seeing a score. A second run needs a change-log line first.

## Delegation

| Task | Agent | Can start |
|---|---|---|
| 1 | `ramt-worker` | Once this plan is accepted |
| 2 | `ramt-worker` | Code now; the real run needs SPEC-002 Task 8 |
| 3 | `ramt-worker`, input review by `ramt-solver` | After 2 |
| 4 | `ramt-worker` | After 3 |

## Review Focus

- A selected example does not fit: the service translates without it, and the caller can tell, so the page never says "examples used" when none was (Task 1, `fitting`).
- A translation raises half-way: the next sentence must not receive the failed sentence's numbers or names. The toolkit keeps placeholders in a queue, so clear it at the start of every call (Task 1).
- The sentence itself contains `###`: translate it without an example, because the separator would be ambiguous (Task 1).
- A batch mixes sentences with and without examples: the adapter switch covers a whole batch, so the two groups are translated separately and returned in the original order (Task 1).
- Few training sentences have a close example: stop below the minimum in Task 2 instead of filling up with weak ones.

---

### Task 1: Context builder and translation service (AC-4)

**Files:** create `src/models/__init__.py`, `src/models/context.py`, `src/models/translation.py`, `tests/models/__init__.py`, `tests/models/test_context.py`, `tests/models/test_translation.py`.

**Produces:**
- `ContextBuilder(tokenizer, processor, example_processor, max_len: int = 256)`, method `build(text: str, matches: list[dict]) -> tuple[str, list[dict]]`: the model input and the matches it contains. Matches are tried in the given order; one that does not fit is skipped. `matches` are SPEC-003 dicts; only `source_text` and `target_text` are read.
- `TranslationService(model, tokenizer, processor, example_processor)`:
  - `load(adapter_dir: Path | None, device: str = "cuda") -> TranslationService` (classmethod); `None` loads the untuned model only, and then any non-empty `matches` raises `ValueError`.
  - `translate(text: str, matches: list[dict] = []) -> str` (the SPEC-008 `Translator`).
  - `fitting(text: str, matches: list[dict]) -> list[dict]`: the matches `translate` would really use.
  - `translate_batch(texts: list[str], matches: list[list[dict]], batch_size: int = 8, force_adapter: bool = False) -> list[str]`. `force_adapter` keeps the adapter on without examples; only for the "adapter without context" system.

- [x] Tests, context: an empty list gives the same string as the untuned input; one example gives exactly the constrained format with the Kannada in native script; an example that does not fit is absent from both the string and the returned list; a sentence containing `###` uses no example; numbers in the example do not enter the query's placeholder map.
- [x] Tests, service with a fake model that records whether the adapter was on: off for empty matches, on for a used example, off when the only example does not fit; a mixed batch keeps its order; after a call that raises, the next call restores its own numbers; empty text returns "" without calling the model.
- [x] Slow test (AC-4): 50 English sentences written into the test, through `load(adapter)` with empty matches and through a separately loaded untuned model with the same batches: outputs identical. Use the SPEC-001 rerun adapter `spikes/001/out/rerun/A`; skip if it is absent.
- [x] One-off parity check, not committed: for the 600 rows of `spikes/001/out/rerun/heldout.jsonl`, `build` gives the same strings as the spike's `build_source`. Record the count in `results.md`.

### Task 2: Examples for every split

**Files:** create `src/models/examples.py`, `tests/models/test_examples.py`.

**Consumes:** `SemanticRetriever.search` (SPEC-003), `data/processed/*.jsonl` (SPEC-002).

**Produces:**
- `python -m src.models.examples --splits train gate_train gate_dev val [--device cuda]` writes `data/processed/examples/<split>.jsonl`: the split's fields plus `matches` (`search(text, k=5)`). It refuses `test`. It saves every 500 rows and resumes after a crash.
- `training_rows(rows: list[dict], builder: ContextBuilder, seed: int = 42) -> list[dict]`, each row with `source_text`, `target_text`, `matches` (0 or 1 long) and `kind`:
  - `retrieved`: every row whose first match has `dense_score` >= 0.65 and fits, with that match;
  - `random`: Q / 8 other rows, each with the first match of a random `retrieved` row (Q is the number of `retrieved` rows);
  - `none`: Q / 8 further rows, no match.
  Random examples must fit too; if one does not, draw another. So the mix is 80 / 10 / 10. Remaining rows are not used. Rows with a placeholder are removed first.

- [ ] Tests: the mix and counts above; same seed gives the same rows; a random match is never the row's own; no row appears twice; no row has a placeholder; an interrupted run resumes to the same file; `test` is refused.
- [x] Assert on the real files: no match equals its own row's English or Kannada after `normalize`.
- [x] Record in `results.md` the share of each split with a first match at 0.5, 0.65, 0.75 and 0.85 or higher. **Stop and ask Amit if Q is under 2,500.**

### Task 3: Training (AC-1)

**Files:** create `src/models/train.py`, `tests/models/test_train.py`.

**Produces:** `python -m src.models.train --run <name> [--overfit] [--smoke]`, writing `runs/<date>-<name>/`: `config.json` (all settings, model name, data manifest hash, code commit, versions, hardware), `log.jsonl` (step, epoch, loss, validation loss per epoch on the first 200 `val` rows that have a match at 0.65, peak memory), `adapter/`.

- [x] Tests with a tiny fake model: accumulation of 2 × 8 takes the same number of optimizer steps as batch 16; only LoRA weights are trainable; labels are padded with -100; an existing run folder is refused.
- [x] Decode three real inputs (short, with numbers, near 256 tokens) with their labels into `results.md`. `ramt-solver` reviews inputs and labels before training.
- [x] `--overfit`: 32 `retrieved` rows, lr 1e-3, 150 epochs, dropout 0. Pass: chrF++ on those rows ≥ 90. Otherwise stop.
- [x] `--smoke`: 20 steps; record peak memory and the time estimate. Stop if the peak is over 7 GB.
- [x] The run: 3 epochs, the last epoch's adapter is kept. No choosing between epochs in Review 1.

### Task 3b: One retraining, `lora-r2` (approved 2026-12-24)

- `training_rows` defaults: any match from 0.5, 90 / 5 / 5. All other settings as in `lora-r1`. The overfit trial is not repeated: only the choice of rows changes.
- [x] `--smoke`, then the full run, then Task 4 again with the same comparisons and pass rule. No third run in Review 1.
- [x] If the trained model without an example beats the untuned one again: make it the fallback in `TranslationService` and change AC-4 and its test.

### Task 4: Preliminary scores on `val`

**Files:** create `src/models/predict.py`, `tests/models/test_predict.py`.

**Produces:** `python -m src.models.predict --run <run> --split val|gate_train|gate_dev --system untuned|adapter_none|retrieved|random` writes `data/predictions/<run>/<split>/<system>.jsonl` in the SPEC-004 input format. Rows are translated in length order for speed and written in the split's order. It saves every 200 rows and resumes.
- `matches` holds what was retrieved for the row (up to 5, unchanged); for `random`, the one match that was offered; for `untuned` and `adapter_none`, an empty list. SPEC-006 reads its features from the `retrieved` file.
- `retrieved` uses the first match whatever its score, if it fits; otherwise the fallback (for the `val` files of `lora-r1` and `lora-r2`: the untuned model). `accepted` is true only when an example was used.
- `random` uses the first match of another row (fixed shuffle, seed 42).

- [ ] Tests: resume gives the same file; `accepted` follows `fitting`; output order; a file from another run is not reused.
- [x] Score all four systems with `python -m src.evaluation score`. Compare on the **matched rows**: first match at 0.75 or higher and fitting. Also report the rows from 0.65, the training cutoff, next to it (fixed on 2026-12-24, before any result). Use `python -m src.evaluation compare <a> <b> --min-score 0.75` with `retrieved` as file A. Report `retrieved − random`, `retrieved − untuned` and `retrieved − adapter_none` with intervals.
- [x] Read the 20 largest gains and 20 largest losses of `retrieved` against `untuned` and label the causes (ramt-evaluate).
- [x] Write `results.md`, `report.md` and the run's one-line verdict. (2026-12-24: pass rule not met; waiting for Amit.) If `retrieved` does not beat `random`, tell Amit before SPEC-006 generates labels.

## Not in this plan (Review 2)

Training on 100,000 rows with resume from a checkpoint, more than one example, final scores on `test`, FLORES-200, IN22 and the challenge sets.
