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

Finding: FLORES (Wikipedia-style) rarely has a close match in a Samanantar (mostly news) pool, so the planned 200 hand-checked FLORES pairs cannot be found. Held-out set change pending the user's decision.
