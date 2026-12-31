---
name: ramt-evaluate
description: Use when scoring translations, comparing baseline against RAMT, building challenge or test sets, tuning the retrieval threshold, running human ratings, doing error analysis, or reviewing reported results before they go into a report or presentation.
---

# RAMT Evaluate

**Core rule:** every number can be regenerated from a saved file, and every comparison changes one thing.

## Metrics (from the ER and class diagrams)

| Metric | Notes |
|---|---|
| chrF (report chrF++) | Primary: suits Kannada morphology |
| BLEU | SacreBLEU; record its signature and tokenizer |
| METEOR | Common implementations have no Kannada stemmer or synonyms, so it is close to word matching; say so |
| BERTScore | Needs a multilingual model; record which |
| Human fluency and adequacy | 1 to 5, raters read Kannada, system hidden, order shuffled |

## Comparison

- Same sentences, preprocessing and decoding settings for baseline and RAMT.
- Add a **random-retrieval control**: if random examples help as much as retrieved ones, retrieval is not the cause.
- Report significance (paired bootstrap) with the score difference.
- Report matched and no-match sentences separately, plus the share that matched. An overall average can hide harm.
- Also report retrieval quality, latency and memory.

## Test sets

General: FLORES-200 and IN22. Challenge sets: rare words, domain terms, long sentences, numbers and named entities, no relevant TM match, deliberately misleading TM match. Each is a versioned file with a note on how it was built. Run the leakage checks in ramt-data first.

The similarity threshold (initially 0.75) is chosen on validation data, never on test.

## Output

Save per-sentence JSONL (source, reference, baseline output, RAMT output, retrieved matches with scores, accepted flag) and a summary JSON or CSV with the config, run ID and code commit, under `results/<date>-<name>/`.

## Error analysis and review

Read at least the 20 largest gains and 20 largest losses and label the cause: wrong retrieval, context copied, entity lost, script error, grammar, other.

Before a result is quoted: files regenerate it, leakage checks passed, baseline was run under identical settings, negative results are included, and the claim says no more than the test set supports.
