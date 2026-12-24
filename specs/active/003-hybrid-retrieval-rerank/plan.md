# Hybrid Retrieval and Reranking Implementation Plan

> **For agentic workers:** use superpowers:subagent-driven-development, with the agents named per task. Steps use checkbox syntax.

**Goal:** `SemanticRetriever.search` returns the best translation-memory examples for a sentence, each with the signals needed to judge it.

**Architecture:** pure signal functions in `src/retriever/signals.py`; `src/retriever/retriever.py` joins the encoder, FAISS index and TM repository from SPEC-002 and reranks. Tests use a fake encoder and a tiny index.

**Tech Stack:** Python 3.11, faiss-cpu, numpy, sqlite3; LaBSE only at run time.

**Spec:** `specs/active/003-hybrid-retrieval-rerank/spec.md`

## Global Constraints

- FAISS top 50, floor filter, signals, weighted rerank, top `k` (default 5).
- Review 1: equal weights over `dense_score`, `lexical_overlap`, `number_match`, `name_match`, `length_ratio`. `same_domain` is returned but has weight 0 while every row is `general`.
- `rerank_score` is the weighted mean, so it stays in 0 to 1. Ties: higher `dense_score`, then `entry_id`.
- Floor: `dense_score` >= 0.5 for Review 1. It only removes noise; the gate decides use.
- All signals compare the query with the candidate's English.
- Do not commit; the user decides when. Review 1 covers AC-1 and AC-2.

## Delegation

| Task | Agent |
|---|---|
| 1, 2 | `ramt-worker`, now, CPU only |
| 3 | main session, after the SPEC-002 `review1` build |

## Review Focus

- A vector id missing from the database: skipped, and the other candidates keep their own scores. `get_by_vector_ids` drops missing ids silently, so match rows by `faiss_vector_id`, never by position (Task 2).
- Same number, different form ("25,000" and "25000"): a match. "25" inside "250": not a match (Task 1).
- Headline or all-capitals text: no false names (Task 1).
- 8-bit index scores slightly above 1: clipped to 1 (Task 2).
- An index smaller than 50: FAISS pads with id -1, which is ignored (Task 2).

---

### Task 1: Signals

**Files:** create `src/retriever/__init__.py`, `src/retriever/signals.py`, `tests/retriever/__init__.py`, `tests/retriever/test_signals.py`.

**Produces**, each `(query: str, candidate: str) -> float` in 0 to 1:
- `lexical_overlap`: Jaccard over sets of `normalize`d words (`src/data/text.py`); 0 when either is empty.
- `number_match`: share of the query's distinct numbers found in the candidate; 1 when the query has none. A number is digits with optional `,` or `.` between digits, thousands commas removed.
- `name_match`: the same share for names. A name is a run of capitalized words; a sentence-initial capitalized word counts only when the next word is capitalized too. "I" is never a name. Text of 3 or more words that are all capitalized gives no names. Names are compared case-insensitively, word by word.
- `length_ratio`: shorter word count / longer word count; 0 when either is empty.

- [x] Tests: one ordinary case, one empty case and every Review Focus line for each function; "Narendra Modi spoke in Delhi." gives the name words narendra, modi, delhi; "The farmers met." gives none.

### Task 2: Retriever (AC-1, AC-2)

**Files:** create `src/retriever/retriever.py`, `tests/retriever/test_retriever.py`; modify `src/embeddings/labse.py`.

**Produces:**
- `SemanticRetriever(encoder, repository, index, floor: float = 0.5, weights: dict[str, float] = EQUAL_WEIGHTS, pool: int = 50)` with `search(text: str, k: int = 5, domain: str | None = None) -> list[dict]`, returning exactly the spec section 5 fields, `rank` from 1.
- `SemanticRetriever.load(tm_dir: Path = Path("data/tm_store"), device: str = "cpu")`: opens `tm.db` and `tm.index`, and stops with a clear message if either is missing or the row and vector counts differ.
- `EmbeddingService.is_too_long(text: str) -> bool`, from the model's own tokenizer and limit. `search` logs a warning when it is true; an encoder without this method is accepted.
- Candidates whose normalized English and Kannada are both equal are returned once.
- `same_domain` is false when `domain` is None.

- [x] Tests: exact field set and order by `rerank_score` (AC-1); two candidates equal except for a wrong number, the right one first (AC-2); empty and whitespace input give `[]` without calling the encoder; nothing above the floor gives `[]`; the too-long warning; every Review Focus line for this task; two threads searching at once.

### Task 3: Check on the real translation memory

- [x] 20 `val` sentences: read the top 5 with their signals and note obvious ranking mistakes in `results.md`.
- [ ] Measure latency on the CPU and record it (the AC-4 target is Review 2).
