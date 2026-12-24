# SPEC-005 Results

| AC | State | Evidence |
|---|---|---|
| AC-1 | Not started | Needs the real data build |
| AC-2, AC-3 | Review 2 | |
| AC-4 | Met with the SPEC-001 adapter; repeat with the trained one | Below |

## Task 1: context builder and translation service (2026-12-24)

- `python -m pytest tests/models -q -m "not slow"`: 40 passed.
- **AC-4:** `python -m pytest tests/models/test_translation.py -m slow`: 50 of 50 sentences identical to a separately loaded untuned model. With the adapter forced on the outputs differ, so the check is not empty.
- Same model input as the SPEC-001 code for all 600 held-out rows (reported by the worker; one-off script, not kept).
- Peak GPU memory 0.77 GB. About 0.3 s per sentence without an example and 0.5 s with one; 0.1 s in batches of 8.

### Finding: numbers, dates and links are sometimes lost

IndicTransToolkit replaces long numbers, dates, emails and links with placeholders (`<ID1>`) and puts the real text back after translation. Two things go wrong:

1. **Untuned model:** it often writes the placeholder as `< ऐ. डि. 1 >`, a form the toolkit does not recognise, so the output shows "ಐ. ಡಿ. 1" instead of the number.
2. **Trained model:** its training text had no placeholders, so it drops or garbles them.

0.9% of 20,000 pairs scoring 0.75 or higher contain a placeholder (Wikipedia 1.9%, ILCI 1.1%, Samanantar 0.6%). **SPEC-001 is not affected:** 1 of its 600 held-out rows has one.

Sentences where every such item survived. The 53 are real pairs whose reference contains all the items; for the trained model the example is another sentence. The 12 are hand-written, with 19 items.

| Setup | 53 real sentences | 19 items in 12 sentences |
|---|---|---|
| Untuned, toolkit as it is | 17 | 18 |
| Untuned, wider placeholder recognition | **40** | not run |
| Untuned, no placeholders | 37 | 9 (emails and links are transliterated) |
| Trained with an example, toolkit as it is | 11 | 11 |
| Trained with an example, wider recognition | 20 | not run |
| Trained with an example, no placeholders | 26 | 10 |

The check is strict: "18 ರಿಂದ 60" for "18-60" counts as lost although it is correct.

**Fix, approved by Amit and built (2026-12-24):** (1) the wider placeholder forms are recognised for every system, including the baseline; (2) a sentence that needs a placeholder is translated by the untuned model without an example, and such rows are left out of training.

With the finished code, whether or not an example is offered: **40 of 53** real sentences (46 of 59 items) and **12 of 12** hand-written ones (19 of 19 items) keep everything. One of the 53 still shows stray placeholder text. The AC-4 test passes again.

Remaining loss: the untuned model sometimes leaves a placeholder out altogether.

## Task 2: examples on the real data (2026-12-24)

Shares per split are in `specs/active/003-hybrid-retrieval-rerank/results.md`. Of the 22,000 training rows, 3,968 have a first match at 0.65 or higher. After removing rows with a placeholder and examples that do not fit, 3,768 remain (minimum 2,500). No match equals its own row's English or Kannada.

## Task 3: review of the real training inputs (2026-12-24)

Reviewed by an Opus agent on all 4,710 training rows (3,768 `retrieved`, 471 `random`, 471 `none`), before the fixes below. Verdict: go, if both trial runs pass.

| Check | Result |
|---|---|
| Training input equals the input at inference | 600 of 600 |
| The sentence to translate is complete at the end of the input | 4,710 of 4,710 |
| Input over 256 tokens or label cut | 0 (longest label 68 tokens) |
| Label in the right script, ends correctly, no source text | all |
| Training text identical to a `val` text | 0; 8 rows are close variants (word overlap 0.8 or higher) |
| Example almost identical to the sentence (0.95 or higher) | 122 (3.2%), none with the same Kannada |

Three real inputs (`python -m src.models.train --inspect`):

| | Example, then the sentence | Tokens |
|---|---|---|
| Short, 0.709 | `date ### ದಿನಾಂಕ ### dating` | 18 |
| With numbers, 0.810 | `In this fair more than 500 farmers from the different villages of the district participated . ### ಈ ಜಾತ್ರೆಯಲ್ಲಿ ಜಿಲ್ಲೆಯ ವಿವಿಧ ಗ್ರಾಮಗಳಿಂದ ಬಂದ 500ಕ್ಕೂ ಹೆಚ್ಚು ರೈತರು ಭಾಗವಹಿಸಿದ್ದರು . ### In this farmer ' s fair almost 500 farmers and women participated .` | 114 |
| Longest, 0.686 | A sentence about Dadra and Nagar Haveli in 1954, then one about the French colonies in 1954 | 256 |

**Fixed before training:**
- The toolkit's Kannada normalizer turns a digit followed by a colon ("6:") into a stray code and loses the digit. It affected 11 labels and 14 inputs. Such labels are dropped and such examples are not used, in training and at inference.
- 6 of the 200 validation rows had an example that does not fit and would have been scored without one. They are replaced.

**Known limits:**
- 15% of the examples contain a Kannada letter the model's source side does not know (ಠ, ಢ, ಛ, ಔ), 0.26% of the tokens.
- For the 32-row trial, even perfect output scores only about 92.5 chrF++ against these references, because the toolkit changes spacing and joiners. The limit stays 90, as planned. This was written before the trial's score was known.

## Task 3: the runs (2026-12-24)

| Run | Result | Limit |
|---|---|---|
| `lora-r1-smoke`, 20 steps from the longest rows | 3.71 GB peak, 0.36 s per step | 7 GB |
| `lora-r1-overfit`, 32 rows, 150 epochs | chrF++ 92.47, the ceiling for these rows | at least 90 |
| `lora-r1`, 4,692 rows (3,755 retrieved, 468 random, 469 none), 3 epochs, 882 steps | 5.1 minutes, 4.78 GB peak | |

Validation loss of `lora-r1` after epochs 1, 2 and 3: 1.534, 1.499, 1.451. It was still falling, so more epochs or data may help in Review 2. The adapter of the last epoch is kept, as planned.
