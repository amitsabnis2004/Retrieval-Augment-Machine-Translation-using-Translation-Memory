# SPEC-004 Results

Review 1 scope: AC-1 to AC-4. `tests/evaluation`: 35 passed (2026-12-24).

## Check against known results (SPEC-001 option A, 200 rows)

| System | SPEC-001 script, raw text | New tool (NFC) | SPEC-001 script on NFC text |
|---|---|---|---|
| Untuned | 36.7441 | 36.9582 | 36.9582 |
| A, no example | 36.3935 | 36.6004 | 36.6004 |
| A, random example | 34.4327 | 34.6288 | 34.6288 |
| A, close example | 35.1502 | 35.3813 | 35.3813 |

The scorers agree exactly on the same text. The difference is NFC normalization, which spec section 6 requires: 14 of 200 references store Kannada vowel signs in two-character form, while no model output does. Close minus random is +0.75 [−0.72, +2.41] here, against +0.72 [−0.75, +2.36] in SPEC-001: still not significant.

## Status

| ID | Status | Evidence |
|---|---|---|
| AC-1 | Met | chrF++, BLEU with signature and METEOR run on the fixture; real BERTScore run below |
| AC-2 | Met | Unit test: identical text gives 100 |
| AC-3 | Met | Unit tests; the fast bootstrap equals direct re-scoring; 2,000 sentences x 1,000 resamples in 0.6 s |
| AC-4 | Met | Fixture run reports matched, unmatched and match share |

## Real BERTScore run (2026-12-31)

`bert-base-multilingual-cased` on the GPU, 2,000 `val` sentences, about 25 s per file once the model is downloaded.

| System | chrF++ | BLEU | METEOR | BERTScore |
|---|---|---|---|---|
| Untuned model | 55.03 | 21.83 | 36.55 | 88.46 |
| Review 1 system (trained model with the gate) | 57.36 | 24.42 | 40.09 | 89.28 |

All four metrics point the same way. No interval was computed for BERTScore.

Notes: METEOR is exact word matching on whitespace tokens, so punctuation stays attached to words. Rest no claim on it.
