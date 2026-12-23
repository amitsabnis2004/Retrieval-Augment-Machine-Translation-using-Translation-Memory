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
