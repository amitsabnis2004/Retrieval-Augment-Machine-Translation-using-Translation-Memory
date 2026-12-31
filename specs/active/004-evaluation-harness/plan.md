# Evaluation Harness Implementation Plan

> **For agentic workers:** use superpowers:subagent-driven-development, with the agents named per task. Steps use checkbox syntax.

**Goal:** one command that scores a saved predictions file and compares two systems with significance.

**Architecture:** pure metric functions, a scorer that writes `summary.json` and `sentences.jsonl`, and a comparison that works on two saved files. No translation model is involved.

**Tech Stack:** Python 3.11, sacrebleu, nltk (METEOR), bert-score, numpy.

**Spec:** `specs/active/004-evaluation-harness/spec.md`

## Global Constraints

- chrF++ = `sacrebleu.metrics.CHRF(word_order=2)`, as in SPEC-001. BLEU is sacrebleu with its signature recorded.
- NFC normalization of reference and output before every metric, and nothing else.
- Paired bootstrap: 1,000 resamples, seed 42, 95% interval, difference = A minus B.
- METEOR uses exact word matching only (no Kannada stemmer or synonyms); the summary says so.
- BERTScore: `bert-base-multilingual-cased`, optional; skipped means null.
- Review 1 covers AC-1 to AC-4. Challenge sets (AC-5) and rating sheets (AC-6) are Review 2.
- Do not commit; the user decides when.

## Delegation

| Task | Agent |
|---|---|
| 1, 2 | `ramt-worker`, now, CPU only |
| 3 | main session, after the SPEC-001 rerun frees the GPU |

## Review Focus

- Two files with the same ids in a different order: compared by id, not by line (Task 2).
- One id missing or repeated in either file: the run stops and names it (Tasks 1, 2).
- Empty output: scores 0, is counted, and stays in the corpus score (Task 1).
- No matched, or no unmatched, sentences: that group is null with n = 0, no crash (Task 1).
- Same text in NFC and NFD form: scores 100 (Task 1).

---

### Task 1: Metrics and scorer (AC-1, AC-2, AC-4)

**Files:** create `src/evaluation/__init__.py`, `src/evaluation/metrics.py`, `src/evaluation/score.py`, `tests/evaluation/__init__.py`, `tests/evaluation/test_metrics.py`, `tests/evaluation/test_score.py`, `tests/fixtures/eval/` (two small systems, about 12 invented rows each).

**Produces:**
- `metrics.py`: `chrfpp`, `bleu`, `meteor`: `(outputs: list[str], references: list[str]) -> float` on a 0 to 100 scale; `sentence_chrfpp(output: str, reference: str) -> float`; `bertscore(outputs, references, device: str = "cpu") -> float`; `bleu_signature() -> str`.
- `score.py`: `load_predictions(path: Path) -> list[dict]` (checks fields, types and ids); `score_file(path: Path, name: str, out: Path = Path("results"), bertscore_fn=None, config: dict | None = None) -> dict`, writing `results/<date>-<name>/summary.json` and `sentences.jsonl` (input fields plus `chrfpp`).
- The summary holds: all metrics for `all`, `matched` and `unmatched`, with n; match share; empty-output count; BLEU signature; BERTScore model or null; run ID; code commit and whether the tree was dirty; library versions; SHA-256 of the input file.
- An existing results folder is never overwritten: stop with a message.

- [x] Tests: identical text gives chrF++ and BLEU 100 (use sentences of 4 words or more for BLEU); every Review Focus line for this task; the fixture's expected summary fields.

### Task 2: Comparison and command (AC-3)

**Files:** create `src/evaluation/compare.py`, `src/evaluation/__main__.py`, `tests/evaluation/test_compare.py`.

**Produces:**
- `paired_bootstrap(a: list[str], b: list[str], references: list[str], metric: str = "chrfpp", n: int = 1000, seed: int = 42) -> dict` with `difference`, `low`, `high`, `significant` (interval excludes 0). Sum per-sentence statistics instead of re-scoring text each time, so 2,000 sentences take seconds; the result must equal direct re-scoring.
- `compare_files(a: Path, b: Path) -> dict`: chrF++ and BLEU for all sentences, plus the matched and unmatched groups as marked in file A; also the share of sentences where A is better, equal and worse. Stops if ids or references differ.
- `python -m src.evaluation score <file> --name <name> [--bertscore] [--device cpu|cuda]` and `python -m src.evaluation compare <a> <b> [--out <json>]`.

- [x] Tests: identical systems give 0, 0, 0 and not significant; a clearly better A gives an interval above 0; same seed gives the same interval; the fast bootstrap equals direct re-scoring on the fixture within 1e-6; every Review Focus line for this task.

### Task 3: Check against known results

- [x] Score the SPEC-001 outputs with the new command and confirm chrF++ matches the numbers in its `results.md`.
- [x] One BERTScore run on the GPU; write `results.md` for AC-1 to AC-4.
