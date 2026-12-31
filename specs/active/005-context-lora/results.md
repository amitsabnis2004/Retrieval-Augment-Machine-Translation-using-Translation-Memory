# SPEC-005 Results

| AC | State | Evidence |
|---|---|---|
| AC-1 | Met | Input review and both trial runs passed: Task 3 below |
| AC-2, AC-3 | Review 2 | |
| AC-4 | Met with the final model `lora-r2` (2026-12-31) and with the SPEC-001 adapter | Task 1 below |

## Task 1: context builder and translation service (2026-12-24)

- `python -m pytest tests/models -q -m "not slow"`: 40 passed.
- **AC-4:** `python -m pytest tests/models/test_translation.py -m slow`: 50 of 50 sentences identical to a separately loaded untuned model. With the adapter forced on the outputs differ, so the check is not empty.
- **AC-4 with the final model (2026-12-31):** the same test with the `lora-r2` adapter passes too, 50 of 50 identical. It now covers both adapters.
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

## Task 4: the four systems on `val` (2026-12-24)

Run `lora-r1`, 2,000 sentences, preliminary. Files: `results/2026-12-24-lora-r1-val/`. An example, if one was found and fits, was used whatever its score (1,674 sentences).

| System | chrF++ | BLEU | METEOR |
|---|---|---|---|
| Untuned model | 55.03 | 21.83 | 36.55 |
| Trained model, no example | 56.60 | 23.72 | 39.10 |
| Trained model, random example | 52.47 | 19.93 | 34.43 |
| Trained model, retrieved example | 52.38 | 20.13 | 35.89 |

chrF++ of the retrieved example minus the other system, 95% interval:

| Compared with | Example from 0.75 (142 sentences, main result) | Example from 0.65 (352) | All 2,000 |
|---|---|---|---|
| Random example | +1.98 [−0.71, +4.59] | +0.18 [−1.88, +2.28] | −0.08 [−0.81, +0.63] |
| Untuned model | +1.15 [−1.58, +4.00] | −1.56 [−3.63, +0.33] | **−2.65 [−3.27, −2.05]** |
| Trained model, no example | −1.84 [−4.05, +0.16] | **−3.90 [−5.67, −2.29]** | **−4.22 [−4.83, −3.65]** |

**Verdict: the pass rule is not met.** The retrieved example does not beat a random one with the interval above 0. By the plan, no gate labels are made until Amit decides.

- **Training itself helps:** without an example, the trained model beats the untuned one by **+1.57 [+1.21, +1.91]** on all 2,000 sentences. By source: ILCI 47.2 to 50.6, Daily 53.8 to 56.2, Wiki 67.2 to 65.9 (worse).
- **Examples hurt this model** in every score range below 0.75, by 4 to 6 points against the same model without one. From 0.75 the loss is smaller and not significant.
- **Little for a gate to win:** choosing perfectly per sentence between the example and the trained model without one gives 57.52, only 0.92 above never using an example (56.60). With the untuned model as the other choice it gives 57.32, 2.29 above the untuned model, but most of that is the effect of training. No similarity cutoff beats "never" by more than 0.05 with either fallback.
- The score hardly predicts the gain over the model without an example (correlation 0.10).

### Reading the largest losses and gains (retrieved against the trained model without an example)

- **Losses (first 13 of the largest 20 read):** in most, the output is a translation of the example, or mixes in its facts: a sentence about converting data into statistics comes out as the example's investment advice. Two lists of names fall into repetition or wrong names.
- **How often:** in 92 of 1,674 sentences the output is closer to the example's Kannada than to the reference, while the model without the example is not. This explains only part of the loss: without these rows it is still −3.21 [−3.77, −2.70].
- **Gains (largest 20):** mostly short sentences and commands, where the example supplies the reference's wording or informal style ("book taxi for now"). Many are other valid wordings, not corrected errors.
- No empty output and no separator text in any system.

### Likely reasons, not proven

- Training used only examples from 0.65 (3,755 rows) and 468 random ones, but at use 79% of the examples score below 0.65. The model had little chance to learn to ignore a weak example.
- IndicTrans2 was itself trained on BPCC, the source of our data, so the untuned model has probably seen many of these sentences (Wiki at 67 chrF++ points that way). Then an example adds little, and all `val` scores are optimistic. FLORES-200 and IN22 in Review 2 are the cleaner test.
- 142 sentences are few: the interval is about ±2.7 points wide.

## Task 3b: the retraining, `lora-r2` (2026-12-24)

20,500 rows (18,470 with the retriever's own example, 1,012 random, 1,018 none); all other settings as in `lora-r1`. 21.6 minutes, 4.67 GB peak, validation loss 1.509, 1.428, 1.399 (not comparable with `lora-r1`: other validation rows). Files: `results/2026-12-24-lora-r2-val/`. The untuned output is identical to the first run's.

| System on 2,000 `val` sentences | chrF++ | BLEU | METEOR | chrF++ of `lora-r1` |
|---|---|---|---|---|
| Untuned model | 55.03 | 21.83 | 36.55 | 55.03 |
| Trained model, no example | **57.36** | **24.42** | **40.09** | 56.60 |
| Trained model, random example | 55.60 | 22.63 | 37.58 | 52.47 |
| Trained model, retrieved example | 55.14 | 22.39 | 38.47 | 52.38 |

chrF++ of the retrieved example minus the other system, 95% interval:

| Compared with | Example from 0.75 (142, main result) | Example from 0.65 (352) | All 2,000 |
|---|---|---|---|
| Random example | +0.99 [−0.33, +2.34] | −0.74 [−1.94, +0.33] | −0.46 [−0.93, +0.00] |
| Untuned model | **+2.93 [+1.40, +4.91]** | +0.93 [−0.53, +2.34] | +0.12 [−0.34, +0.56] |
| Trained model, no example | −0.12 [−1.41, +1.16] | **−1.93 [−3.01, −0.86]** | **−2.22 [−2.61, −1.83]** |

**Verdict: the pass rule is missed again** (+0.99, interval includes 0). By the approved rule there is no third run in Review 1. The hypothesis "retrieved context beats random context" is not supported on this data.

- **Training helps clearly:** the trained model without an example beats the untuned one by +2.34 [+1.95, +2.72]. Wiki is the exception (65.8 against 67.2). The fallback change is therefore in force.
- **The gain over the untuned model from 0.75 (+2.93) is not a gain from the examples:** the same model without one does as well (difference −0.12).
- **The retraining fixed the copying:** the output follows the example instead of the sentence in 5 of 1,674 cases (92 before). What remains is a general loss of 2 to 3 points below 0.75: words dropped, facts mixed up in long sentences, longer lists of names damaged.
- **Little room for a gate:** a perfect choice per sentence between the example and the trained model alone gives 58.29, 0.93 above never using an example. The SPEC-006 stop rule asks for at least 1 point, measured on `gate_dev`. The best similarity cutoff gives nothing (57.36 at best, the same as never).
- The largest losses and gains were read again (17 losses, 10 gains). Several are only another valid wording ("nice music": ಒಳ್ಳೆಯ or ಸುಂದರ ಸಂಗೀತ), which a single reference cannot judge.
- Two runs were judged on the same `val` sentences, so the second result is slightly favoured. The caveats of the first run (the baseline has probably seen these sentences; few close examples) still hold.

## The base model with the TM example (2026-12-31)

System `untuned_retrieved`: the untuned model gets exactly the input that `retrieved` gives the trained model. Added for comparison after the Review 1 results were known; it changes no decision. Files: `results/2026-12-31-lora-r2-val-base-tm/` and the `*-bertscore` folders.

| System on 2,000 `val` sentences | Without a usable example | chrF++ | BLEU | METEOR | BERTScore |
|---|---|---|---|---|---|
| Untuned, no example | | 55.03 | 21.83 | 36.55 | 88.46 |
| Untuned, retrieved example | Untuned model | 29.09 | 1.39 | 18.07 | 70.42 |
| Trained, no example | | 57.36 | 24.42 | 40.09 | 89.28 |
| Trained, retrieved example (`policy_always`) | Trained model | 55.58 | 22.87 | 38.88 | 88.80 |

| Effect of the example, chrF++ | All 2,000 | Example from 0.65 (352) | Example from 0.75 (142) |
|---|---|---|---|
| Untuned model | −25.94 [−26.92, −24.97] | −29.01 [−31.16, −26.87] | −24.20 [−27.65, −21.07] |
| Trained model | −1.78 [−2.15, −1.42] | −1.93 [−3.01, −0.86] | −0.12 [−1.41, +1.16] |

- **Cause:** the untuned model treats the whole input as text to translate. In 1,382 of the 1,674 sentences with an example, its output is closer to the example's Kannada than to the reference (untuned without an example: 42; trained with one: 40). The median output is 2.3 times as long as the reference. In the samples read, it translates the example and then the sentence, or only the example, sometimes followed by a long row of dots.
- **Reading:** the training taught the model to handle this input. It does not show that a TM cannot help an untuned model in some other way, and beating this system says nothing about the value of the TM.
- **Check:** the same 1,674 sentences use an example as in `retrieved`. Of the other 326, 324 are identical to the untuned output; two differ, probably because of other batches.
- `policy_always` scores 55.58 and `retrieved` 55.14 with the same examples: the `retrieved` file still uses the untuned model where no example is usable.
