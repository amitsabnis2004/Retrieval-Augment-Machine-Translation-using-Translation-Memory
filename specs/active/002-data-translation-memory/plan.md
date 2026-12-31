# Data and Translation Memory Implementation Plan

> **For agentic workers:** use superpowers:subagent-driven-development, with the agents named per task. Steps use checkbox syntax.

**Goal:** one command that builds leakage-free splits, a SQLite translation memory and a matching FAISS index at the `review1` and `review2` scales.

**Architecture:** small modules under `src/` (text filters, source loaders, LaBSE encoder, splitting, TM repository, FAISS index) joined by `src/data/build.py`. Every step is a pure function over lists of row dicts, so tests run on fixtures with a fake encoder; only the real build touches the GPU and the network.

**Tech Stack:** Python 3.11, datasets, huggingface_hub, sentence-transformers (LaBSE), faiss-cpu 1.9.0.post1, sqlite3, numpy, pytest.

**Spec:** `specs/active/002-data-translation-memory/spec.md`

## Global Constraints

- Run with `.venv\Scripts\python.exe`; `HF_HOME=D:\hf-cache`; token from `.env` (`HF_TOKEN`), never printed or logged.
- `seed=42`; `pathlib.Path`; `encoding="utf-8"` on every read and write.
- Outputs: `data/processed/`, `data/tm_store/`, `data/raw/` (all gitignored); `data/manifests/*.json` and `tests/fixtures/data/` are committed.
- Row dict keys everywhere: `id`, `source_text`, `target_text`, `domain`, `corpus_source`, `align_score`.
- `id` = `str(uuid.uuid5(uuid.NAMESPACE_URL, f"ramt:{normalize(source_text)}"))`, so rebuilds give the same IDs.
- Filters: Kannada letters (U+0C80 to U+0CFF) ≥ 90% of the Kannada side's letters; no Kannada letter on the English side; character ratio Kannada / English in [0.5, 3.0].
- Alignment thresholds start at 0.75 (TM and training splits) and 0.80 (`val`, `test`); Task 7 fixes them.
- Sizes (`review1` / `review2`): TM 60,000 / 500,000; train 22,000 / 100,000; gate_train 5,000; gate_dev 1,000; val 2,000; test 2,000.
- `domain` = `general` for every row.
- Do not commit; the user decides when.

## Delegation

| Task | Agent |
|---|---|
| 1 to 6 code and tests | `ramt-worker` (1, 3 and 5 may run in parallel: different files) |
| Test runs, real build in Task 8 | `ramt-runner` |
| Review of Task 6 before the real build; any `ESCALATE:` | `ramt-solver` |
| Task 7 marks | User |

## Review Focus

- A sentence that is in the TM and also, after normalization, in `test`: must be removed from one (Task 4 test `test_split_disjoint_after_normalization`).
- BPCC TSV rows with a missing or extra column: skipped and counted, never shifted (Task 2 test `test_bpcc_bad_row_skipped`).
- A source smaller than its share of a split: the shortfall is recorded in the manifest, not filled by relaxing filters (Task 6 test `test_shortfall_recorded`).
- Rebuild from the same inputs gives the same `id`s, split membership and `faiss_vector_id`s (Task 6 test `test_rebuild_identical`).
- Search results map back to the right TM row after a database reopen (Task 5 test `test_ids_resolve_after_reopen`).

---

### Task 1: Package and text filters

**Files:** Create `src/__init__.py`, `src/data/__init__.py`, `src/data/text.py`, `tests/__init__.py`, `tests/conftest.py` (sets `KMP_DUPLICATE_LIB_OK=TRUE`, as in `spikes/001/conftest.py`), `pytest.ini` (`testpaths = tests`, marker `slow`), `tests/data/test_text.py`.

**Produces:**
- `normalize(text: str) -> str`: same behaviour as `spikes/001/data.py:normalize`.
- `pair_id(source_text: str) -> str`: the uuid5 rule above.
- `reject_reason(en: str, kn: str) -> str | None`: `"empty"`, `"wrong_script"`, `"length_ratio"` or `None`.

- [x] Tests: `normalize("  Hello,   WORLD! ") == "hello world"`; `reject_reason("", "ಮಳೆ") == "empty"`; `reject_reason("Rain", "बारिश") == "wrong_script"`; `reject_reason("ಮಳೆ", "ಮಳೆ") == "wrong_script"`; `reject_reason("It is raining heavily in Bengaluru today.", "ಮಳೆ") == "length_ratio"`; `reject_reason("It rained.", "ಮಳೆ ಬಂತು.") is None`; `pair_id("Hello, world") == pair_id("hello world")`.
- [x] Run `.venv\Scripts\python.exe -m pytest tests -q`; expect failures; implement; expect pass.

### Task 2: Source loaders and fixture

**Files:** Create `src/data/sources.py`, `tests/fixtures/data/` (with `README.md` naming sources and licences), `tests/data/test_sources.py`.

**Produces:**
- `load_bpcc(part: str, root: Path | None = None) -> Iterator[dict]`: `part` in `wiki`, `daily`, `ilci`, `massive`; reads `<part>/kan_Knda.tsv` from `root` (fixture) or `hf_hub_download("ai4bharat/BPCC", ..., repo_type="dataset")`. Real TSV header (checked): `src_lang`, `tgt_lang`, `src`, `tgt` (tab-separated, 4 columns; `eng_Latn` / `kan_Knda` in the first two). Rows per part: wiki 32,193; daily 8,489; ilci 76,539; massive 16,478; 0 bad rows in any. Yields `{source_text, target_text, corpus_source: "bpcc_<part>"}`; skips rows with the wrong column count and counts them in a `stats` dict passed in.
- `load_samanantar(limit: int, root: Path | None = None) -> Iterator[dict]`: streams `ai4bharat/samanantar` config `kn` (as `spikes/001/data.py:load_samanantar`), `corpus_source: "samanantar"`.
- `load_eval_texts(root: Path | None = None) -> set[str]`: normalized English and Kannada of FLORES-200 dev and devtest (`eng_Latn`, `kan_Knda`; download the tarball into `data/raw/flores/` as in SPEC-001 Task 2) and IN22-Gen and IN22-Conv (`ai4bharat/IN22-Gen`, `ai4bharat/IN22-Conv`, English and Kannada columns; if gated or missing, ESCALATE).
- Fixture: about 1,000 pairs: 900 real BPCC-H-Daily pairs plus injected rows: 20 exact duplicates, 20 near-duplicates differing in case and punctuation, 20 wrong-script, 20 length-mismatched, 5 empty, 5 FLORES dev sentences, 5 IN22 sentences, 3 malformed TSV rows. A fixture FLORES/IN22 file holds the injected evaluation sentences.

- [x] Tests: `test_bpcc_reads_fixture` (row count = good rows; keys as above); `test_bpcc_bad_row_skipped` (3 malformed rows counted in `stats["bad_rows"]`, and the row after each is read correctly); `test_eval_texts_fixture` (contains the 10 injected evaluation sentences, normalized).
- [x] Run, fail, implement, pass. Then, outside pytest, load 5 rows of each real BPCC part and 5 Samanantar rows; paste them in the task report.

### Task 3: LaBSE encoder and alignment scores

**Files:** Create `src/embeddings/__init__.py`, `src/embeddings/labse.py`, `src/data/align.py`, `tests/fakes.py`, `tests/data/test_align.py`.

**Produces:**
- `class EmbeddingService(model_name: str = "sentence-transformers/LaBSE", device: str = "cuda", batch_size: int = 256)` with `encode(texts: list[str]) -> np.ndarray` (float32, shape (n, 768), L2-normalized).
- `tests/fakes.py: FakeEncoder(dim: int = 16)`: same `encode` signature; deterministic vectors from a hash of `normalize(text)`, so equal normalized texts get equal vectors.
- `align_scores(pairs: list[dict], encoder) -> np.ndarray`: row-wise cosine of `encode(source_text)` and `encode(target_text)`.

- [x] Tests: `FakeEncoder` output is normalized and deterministic; `align_scores` returns 1.0 for a pair whose two sides normalize to the same text and a lower value otherwise; output length equals input length; empty input returns shape (0,).
- [x] Run, fail, implement, pass. One `slow` test: real LaBSE scores `("It is raining.", "ಮಳೆ ಬರುತ್ತಿದೆ.")` above 0.6 and `("It is raining.", "ಅವನು ಶಾಲೆಗೆ ಹೋದನು.")` lower.

### Task 4: Deduplicate, remove leaks, split

**Files:** Create `src/data/split.py`, `tests/data/test_split.py`.

**Consumes:** `normalize`, `pair_id` (Task 1).
**Produces:**
- `dedupe(rows: list[dict], stats: dict) -> list[dict]`: keeps the first row per normalized `source_text`; counts drops.
- `remove_leaks(rows: list[dict], banned: set[str], stats: dict) -> list[dict]`: drops a row if its normalized English or Kannada is in `banned`.
- `split(rows: list[dict], sizes: dict[str, int], seed: int = 42, strict: dict[str, float] | None = None) -> tuple[dict[str, list[dict]], dict[str, int]]`: shuffles with `random.Random(seed)` after sorting by `id`; per `corpus_source` takes each split's share in proportion to that source's share of the pool; the splits in `strict` (`{"val": 0.80, "test": 0.80}`) draw only from rows with `align_score` at or above their value. Fills `val`, `test`, `gate_dev`, `gate_train`, `train`, then `tm`, in that order. Returns the splits and a shortfall dict (split name → missing rows).

- [x] Tests: `test_dedupe_case_and_punctuation`; `test_remove_leaks_either_side`; `test_split_sizes_and_shortfall` (pool too small for `tm` → shortfall reported, other splits full); `test_split_disjoint_after_normalization`; `test_split_stratified` (source shares in each split within ±2 rows of the pool share for a 2-source pool); `test_split_strict_val_test` (no `val`/`test` row below 0.80); `test_split_deterministic` (same input in a different order gives the same splits).
- [x] Run, fail, implement, pass.

### Task 5: TM repository and FAISS index

**Files:** Create `src/tm_indexer/__init__.py`, `src/tm_indexer/store.py`, `src/tm_indexer/index.py`, `tests/tm_indexer/test_store.py`, `tests/tm_indexer/test_index.py`.

**Produces:**
- `class TranslationMemoryRepository(db_path: Path)`: `create()` makes table `translation_memory_entry` with the spec's columns and types; `add(rows: list[dict]) -> None` assigns `faiss_vector_id` 0..n-1 in input order and `created_at` (ISO 8601 UTC); `get_by_vector_ids(ids: list[int]) -> list[dict]` in the order given; `count() -> int`.
- `build_index(vectors: np.ndarray, m: int = 32, ef_construction: int = 200) -> faiss.Index`: `IndexHNSWSQ(dim, ScalarQuantizer.QT_8bit, m, METRIC_INNER_PRODUCT)`, trained on the vectors, vectors added in `faiss_vector_id` order; `efSearch` set by `set_ef(index, ef: int)`.
- `save_index(index, path: Path)`, `load_index(path: Path) -> faiss.Index`.
- `recall_at_k(index, vectors: np.ndarray, queries: np.ndarray, k: int = 10) -> float`: mean overlap of top-k with `IndexFlatIP` exact search.

- [x] Tests: `test_schema_columns` (names and declared types match the spec); `test_vector_ids_sequential`; `test_ids_resolve_after_reopen` (build with `FakeEncoder` vectors, save index and database, reopen both, search a TM sentence, top hit's row has that `source_text`); `test_count_equals_ntotal`; `test_recall_on_random_vectors` (2,000 random normalized vectors, `recall_at_k` ≥ 0.95 at `efSearch` 128).
- [x] Run, fail, implement, pass.

### Task 6: Build command and manifest

**Files:** Create `src/data/build.py`, `src/data/scales.py`, `tests/data/test_build.py`.

**Consumes:** Tasks 1 to 5.
**Produces:** `python -m src.data.build --scale fixture|review1|review2 [--out data]`; `build(scale: str, out: Path, encoder=None, stop_after: str | None = None) -> dict` returns the manifest; `stop_after="align"` stops after alignment scoring, before the 0.75 cut, and writes the scored pool to `data/processed/pool_scored.jsonl` (for Task 7). `scales.py` holds the size table and thresholds; scale `fixture` uses sizes tm 400, train 150, gate_train 60, gate_dev 30, val 40, test 40 and reads `tests/fixtures/data/`.

Steps inside `build`: load sources (Samanantar limit = 3 × the scale's total so filters have room) → `reject_reason` → `align_scores` → drop below 0.75 → `dedupe` → `remove_leaks` → `split` → write `data/processed/*.jsonl` (sorted by `id`) → `TranslationMemoryRepository` for `tm` → `encode` TM English → `build_index` → `data/manifests/<scale>.json`.

Manifest: `scale`, `seed`, `created_at`, sources with licence and URL, counts after each step overall and per `corpus_source`, thresholds, split sizes, shortfall, `efSearch`, SHA-256 of every output file, library versions (transformers, sentence-transformers, faiss, datasets).

- [x] Tests (fixture scale, `FakeEncoder`): `test_fixture_build_counts` (each injected bad row type dropped with its reason counted; the 10 evaluation sentences absent from every output); `test_no_overlap_any_pair` (AC-2 over all outputs); `test_db_rows_equal_index` (AC-3); `test_rebuild_identical` (two builds into two folders: identical JSONL bytes, same `id` → `faiss_vector_id`); `test_shortfall_recorded`; `test_manifest_fields` (AC-6 keys present).
- [x] Run, fail, implement, pass.
- [x] `ramt-solver` reviews Tasks 4 to 6 for leakage and determinism before Task 8.

### Task 7: Threshold and alignment hand check (AC-5)

**Files:** Create `src/data/check_sheets.py`.

**Produces:** `python -m src.data.check_sheets --scale review1` writes `data/checks/threshold.csv` (100 pairs with score 0.65 to 0.75 and 100 with 0.75 to 0.85, shuffled, no score column) and, after the build, `data/checks/ac5_tm.csv` and `data/checks/ac5_test.csv` (100 random pairs each); columns `id, source_text, target_text, aligned`. `--count <file>` prints aligned counts (by band for the threshold sheet).

- [x] Generate the threshold sheet from the cleaned pool of a `review1` build without splits (`build(..., stop_after="align")`).
- [x] **User step:** mark `aligned` 1 or 0 (1 = the Kannada translates the English, even loosely). Keep 0.75 if at most 5 of the 100 above-0.75 pairs are 0; otherwise raise to 0.80 and recheck with a new sheet. Record the counts and the threshold in `results.md` and the spec change log. (2026-12-24: failed, 19 of 100; replaced by the step below.)
- [x] **User step:** mark `data/checks/recheck.csv` (100 pairs). Set the Samanantar and MASSIVE cutoffs in `src/data/scales.py` by the rule in spec section 4. (2026-12-24: all groups failed; both sources dropped.)
- [x] New `review1` sizes approved (2026-12-24): TM 60,000, train 22,000.

### Task 8: Real build and results

- [x] `ramt-runner`: `python -m src.data.build --scale review1`; log to `data/build_review1.log`; report counts, shortfall and runtime.
- [ ] `python -m src.data.check_sheets --scale review1 --ac5` for AC-5; an Opus agent marks both sheets (2026-12-24: 12 and 5 wrong, **fails**; Amit accepted the data for Review 1 with AC-5 recorded as failed). Pass: at most 5 misaligned in `tm`, at most 3 in `test`.
- [x] Recall script (`src/data/verify.py`) for AC-4 on 1,000 `val` English queries; raise `efSearch` until ≥ 0.95; record the value in the manifest.
- [x] Write `results.md` with the command and real output for AC-1 to AC-6.
- [x] Update `diagrams/code/offline-tm-diagram2.uml`: FLORES-200 removed as a TM source, BPCC-H added, alignment filter step added.
