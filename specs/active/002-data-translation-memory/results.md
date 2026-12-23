# SPEC-002 Results

AC-1 to AC-6: open until the real build (Task 8).

## Task 7: alignment threshold (2026-12-24)

`python -m src.data.check_sheets --count data/checks/threshold.csv`, 200 pairs marked by Amit:

| Band | Aligned | Not aligned |
|---|---|---|
| LaBSE 0.65 to 0.75 | 83 | 17 |
| LaBSE 0.75 to 0.85 | 81 | **19** (limit 5) |

**The 0.75 threshold fails.** A few marks are debatable, but not enough to change the result.

### Why raising it to 0.80 will not help

- The score does not separate good from bad pairs in this range: AUC 0.51, where 0.5 is chance. Between 0.80 and 0.85 alone, 18 of 92 pairs are wrong.
- Samanantar was already mined with this score: it has 6,077 pairs at 0.775 to 0.80 and 56,475 at 0.80 to 0.825. Our filter repeats the one it has passed.
- The errors depend on the source (both bands together):

| Source | Marked | Wrong |
|---|---|---|
| Samanantar | 114 | 27 (24%) |
| BPCC MASSIVE (2 of them also in Daily) | 8 | 6 |
| BPCC ILCI, Wiki and Daily | 78 | 3 (4%) |

- Filters built on our own translation are only a little better (AUC 0.57 to 0.69) and reach 4% wrong only by dropping 88% of the pairs. They would also favour the untuned model if used on `val` or `test`.

### What dropping Samanantar would cost

Share of 2,000 sentences with an example at 0.75 or higher in a 50,000-pair TM (one sample, seed 42):

| Sources | Share | Unique pairs at 0.75 or higher |
|---|---|---|
| All, as planned | 28% | 267,953 |
| ILCI, Wiki, Daily, MASSIVE | 16% | 106,581 |
| ILCI, Wiki, Daily | 10% | 95,070 |

Keeping only high-scoring Samanantar pairs, with a larger TM (1,500 sentences, all sources but Samanantar at 0.75):

| Samanantar kept from | Unique pairs | TM of 50,000 | TM of 90,000 |
|---|---|---|---|
| 0.90 | 124,827 | 21% | 25% |
| 0.85 | 169,099 | 27% | **31%** |
| 0.85, without MASSIVE | 157,588 | 25% | 29% |

SPEC-005 needs at least 2,500 of its 10,000 training sentences (25%) to have a close example, so the human sources alone are too few.

### Follow-up sheet

`python -m src.data.check_sheets --scale review1 --recheck` wrote `data/checks/recheck.csv`: 100 new pairs, namely 40 Samanantar at 0.85 to 0.90, 40 Samanantar at 0.90 or higher, 20 MASSIVE at 0.75 or higher.

**Rule, approved by Amit on 2026-12-24 before marking:** a group is kept if at most 5% of it is wrong (at most 2 of 40, or 1 of 20).
- ILCI, Wiki and Daily keep 0.75.
- Samanantar is used from 0.85 if both its groups pass, from 0.90 if only the higher one passes, and not at all otherwise.
- MASSIVE is used from 0.75 if it passes, otherwise dropped.
- The Review 1 TM grows from 50,000 to 90,000 pairs, so that more sentences find a close example.
- AC-5 stays as it is: the finished TM and test set still get their own hand check.

### Result of the follow-up sheet (marked by Amit, 2026-12-24)

| Group | Marked | Wrong | Limit | Result |
|---|---|---|---|---|
| Samanantar 0.85 to 0.90 | 40 | 13 | 2 | Fails |
| Samanantar from 0.90 | 40 | 9 | 2 | Fails |
| MASSIVE from 0.75 | 20 | 6 | 1 | Fails |

By the rule, Samanantar and MASSIVE are not used. A few marks are strict, but too few to change any group. ILCI, Wiki and Daily remain: 97,464 usable pairs (61,150, 29,924 and 6,390).

### How many sentences find a close example now

3,000 training sentences from the three human sources, seed 42, exact nearest neighbour in a 60,000-pair TM:

| Example scores at least | Human TM | Human TM plus the 20,421 Samanantar pairs from 0.90 |
|---|---|---|
| 0.60 | 44.9% | 46.6% |
| 0.65 | 26.8% | 27.9% |
| 0.70 | 15.9% | 16.8% |
| 0.75 | 9.8% | 10.4% |

- Samanantar adds almost nothing for these sentences, so dropping it costs little. The earlier 25 to 31% came mostly from Samanantar sentences finding each other.
- With the real retriever, the example the model would get reaches 0.75 for 7.8% (TM 60,000, 22,000 training rows: about 1,700 rows) or 7.1% (TM 50,000, 30,000 training rows: about 2,100 rows). SPEC-005 needs 2,500.
- By source at 0.75: Daily 60%, ILCI 6%, Wiki 5%.

## Agreement between Amit and the Opus marker (2026-12-24)

From here on a separate Opus agent marks the sheets. Before that, it marked 100 of the 300 pairs Amit had marked (random, seed 42), without seeing his marks, the scores or the sources. All marks: `data/checks/calibration_2026-12-24.csv` (not committed).

| | Agent: wrong | Agent: fine |
|---|---|---|
| **Amit: wrong** | 16 | 8 |
| **Amit: fine** | 13 | 63 |

- They agree on 79 of 100 pairs (Cohen's kappa 0.46, moderate).
- The agent is slightly stricter overall: 29 wrong against 24.
- It found clear errors Amit had passed, such as "jalebi" translated as "jelly" and "nausea" as "drowsiness". It passed 8 pairs Amit had rejected, mostly short ones with a small addition.
- So the marks to come are not equal to a human check, and their counts are not directly comparable with the first two sheets.
- On the 19 pairs from ILCI, Wiki and Daily, the sources still in use, Amit rejected none and the agent 3. With such a small sample this is only a hint, but AC-5 may turn out harder to pass with this marker.

## Task 8: the Review 1 build (2026-12-24)

`python -m src.data.build --scale review1 --light` took 16 minutes, then `python -m src.data.verify --scale review1` recomputed the checks from the files on disk. Logs: `data/build_review1.log`, `data/verify_review1.log`; manifest: `data/manifests/review1.json`.

| Set | Pairs | ILCI | Wiki | Daily |
|---|---|---|---|---|
| TM | 60,000 | 37,760 | 18,320 | 3,920 |
| train | 22,000 | 13,845 | 6,717 | 1,438 |
| gate_train | 5,000 | 3,147 | 1,527 | 326 |
| gate_dev | 1,000 | 630 | 305 | 65 |
| val, test | 2,000 each | 1,208 | 662 | 130 |

No set is short; 5,672 pairs are unused.

| Criterion | Result |
|---|---|
| AC-1 one command, filters fire | Pass: 343,699 pairs read; 13,481 rejected (5,465 length, 5,815 quotes, 2,201 script); 99,408 left after the alignment and source rules; 1,736 duplicates removed. Fixture tests pass |
| AC-2 no overlap | Pass: 0 shared sentences in 21 comparisons (all sets with each other and with 9,059 FLORES-200 and IN22 sentences) |
| AC-3 rows match vectors | Pass: 60,000 rows and vectors; every stored vector matches its own sentence (lowest cosine 0.99998) |
| AC-4 recall@10 | Pass: 0.990 on 1,000 `val` sentences, `efSearch` 128 (limit 0.95) |
| AC-5 misaligned pairs | **Fail:** 12 of 100 in the TM (limit 5), 5 of 100 in `test` (limit 3), marked by a model |
| AC-6 manifest | Pass: all fields present; sizes and file hashes match |

### AC-5 (marked by an Opus agent, not by a person)

`python -m src.data.check_sheets --scale review1 --ac5` drew 100 TM and 100 `test` pairs. The agent got them mixed, without scores, sources or limits. Marks: `data/checks/ac5_*_marked_opus_2026-12-24.csv` (not committed).

| Source | TM wrong | `test` wrong |
|---|---|---|
| ILCI | 9 of 62 | 4 of 65 |
| Wiki | 2 of 29 | 1 of 31 |
| Daily | 1 of 9 | 0 of 4 |
| **All** | **12 of 100** | **5 of 100** |

- All 17 rejected pairs are the same sentence on both sides with a mistake in the translation: a wrong place (Patan, Patna), a wrong number ("one or two" as "two or three"), swapped facts, or added or lost details. None is a pair of unrelated sentences.
- The agent was unsure about 7 of the 17 (4 in the TM, 3 in `test`). Without those it would be 8 and 2, so the TM fails either way.
- The agent's instructions were stricter than Amit's ("translates the English, even loosely"): they named wrong names, numbers and missing parts as reasons to reject. On these sources Amit rejected 3 of 78 pairs in the first sheet.
- A higher LaBSE cutoff is not expected to help: the score did not separate good from bad pairs in Task 7 (AUC 0.51), and the 5 rejected `test` pairs score 0.80 to 0.90.
