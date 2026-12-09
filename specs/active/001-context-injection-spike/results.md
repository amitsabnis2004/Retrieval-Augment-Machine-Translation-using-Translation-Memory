# SPEC-001 Results

## AC-1: Tokenization

Command: `.venv\Scripts\python.exe spikes/001/tokens.py` (HF_HOME=D:\hf-cache). Data: first 200 lines of FLORES-200 dev `kan_Knda`. Output: `spikes/001/out/tokens.json`.

| Kannada form | Source side: unknown pieces / round-trip CER | Target side: unknown pieces / round-trip CER |
|---|---|---|
| Native script | 0.90% / 3.99% | 0.03% / 1.53% |
| Mapped to Devanagari | 4.45% / 14.13% | 0.08% / 1.49% |

Findings:
- The source (English) vocabulary splits native Kannada into single characters and vowel signs, e.g. `▁ ಅ ಂ ದ ಾ ಜ ು`. Median length of a Kannada sentence on the source side is 127 pieces, against 26 for English.
- Devanagari mapping is worse on the source side: Kannada short e and o (`ಎ`, `ಒ`, `ೆ`) map to Devanagari characters missing from the source vocabulary.
- The target side handles both forms; it was trained on Devanagari (6,351 pieces against 23,075 native).
- Part of the native round-trip error is lost zero-width non-joiners (U+200C), not real loss.

Consequence for option A: pass the example in **native Kannada**, not Devanagari. An example pair plus query is about 26 + 127 + 26 pieces (median), so long examples will hit the 256 limit and must be cut before the query.

## Task 3: Data and examples

Command: `.venv\Scripts\python.exe spikes/001/data.py` (396 s). Tests: 8 passed. Manifest: `spikes/001/out/data_manifest.json`.

- Streamed 57,244 Samanantar `kn` pairs: 2,244 duplicates dropped, 0 FLORES leaks. Pool 50,000, training 5,000.
- Best-neighbour score on training rows: median 0.699; 2,490 at 0.7 or higher, 1,080 at 0.8, 238 at 0.9.
- FLORES-200 dev (997 sentences): median 0.472, max 0.836; only **7** at 0.7 or higher.

Finding: FLORES (Wikipedia-style) rarely has a close match in a Samanantar (mostly news) pool, so the planned 200 hand-checked FLORES pairs cannot be found.

### Held-out set (changed 2026-12-08, see spec change log)

Command: `.venv\Scripts\python.exe spikes/001/data.py heldout` (61 s). Tests: 11 passed. Manifest: `spikes/001/out/heldout_manifest.json`.

- 5,000 further Samanantar pairs, disjoint from pool and training (checked by `assert_disjoint`); 1,854 have an example scoring 0.75 or higher.
- 200 sampled at random (seed 42): score median 0.809, max 0.997; 113 at 0.8 or higher, 27 at 0.9 or higher.
- A score near 0.85 can still be a weak match (e.g. "Who committed the murder?" | "Who was killed?"), so the hand check matters.
- Spot-check of 50 rows (Amit, 2026-12-09): **29 yes, 21 no: FAIL** (needs 40).
- Raising the cutoff does not help: share judged useful is 0.58 at score ≥ 0.75, 0.50 at ≥ 0.8, 0.59 at ≥ 0.85, 0.62 at ≥ 0.9 (8 rows). Word overlap does not predict the marks either (mean Jaccard 0.36 yes vs 0.38 no; mean chrF++ 39.4 vs 39.4).
- Finding: neither LaBSE similarity nor surface overlap predicts whether a person judges an example useful. This is evidence for SPEC-006: a single similarity threshold is a poor use-or-skip rule.

## AC-2: Untuned baseline

Command: `.venv\Scripts\python.exe spikes/001/baseline.py` (47 s). Output: `spikes/001/out/baseline.jsonl`, `baseline_summary.json`. Settings: beams 5, max length 256, seed 42.

| Set | Rows | chrF++ |
|---|---|---|
| All held-out | 200 | **36.74** |
| Marked useful | 29 | 39.68 |
| Marked not useful | 21 | 37.36 |

Checks: no empty outputs, every output in Kannada script. Median source length is 5 words.

Why the score is low: Samanantar references are mined, not written for these sentences, and some are loose or wrong ("Do not eat." has an unrelated slang reference; "Happy Fathers Day." has a reference that adds "he tweeted"). Many outputs are correct but differ from the reference. The same references are used for every system, so paired comparisons in AC-3 stay valid; absolute scores here are not comparable with FLORES results.
