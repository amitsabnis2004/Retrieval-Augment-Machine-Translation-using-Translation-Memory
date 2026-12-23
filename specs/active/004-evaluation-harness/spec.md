---
id: SPEC-004
title: Evaluation harness and challenge sets
type: component
status: in-progress
owner: Sujit Lakshman B
depends_on: [SPEC-002]
created: 2026-12-07
---

## 1. Problem
Without one fixed way of scoring, baseline, RAMT and gate results cannot be compared.

## 2. Goal and non-goals
**Goal:** one command that scores any system's outputs and compares two systems.
**Non-goals:** training, COMET-22, a results dashboard.

## 3. Background
ramt-evaluate skill, `er-diagram-diagram6.uml`, `class-diagram-diagram7.uml` (`EvaluationService`).

## 4. Approach
Score saved output files, independent of any model, so runs can be re-scored without a GPU.

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| In | Predictions JSONL | `id: str, source_text: str, reference: str, output: str, matches: list, accepted: bool` (`accepted` is true when at least one example was used) | 005, 006 |
| Out | `results/<date>-<name>/summary.json` | Metrics, config, run ID, code commit | Report |
| Out | `results/<date>-<name>/sentences.jsonl` | Input fields plus sentence chrF++ | 006 labels |
| Out | `data/challenge/<set>.jsonl` plus a note | Same fields as test splits | 005, 006 |

## 6. Behaviour and edge cases
Missing or duplicate IDs stop the run. Empty output scores zero and is counted. All text is NFC normalized the same way for every system. A sentence is **matched** when `accepted` is true. BERTScore uses `bert-base-multilingual-cased` and may be skipped (reported as null, never as 0).

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | Reports chrF++, BLEU with signature, METEOR and BERTScore | Run on fixture |
| AC-2 | Identical output and reference give chrF++ and BLEU of 100 | Unit test |
| AC-3 | Two-system comparison gives difference and paired-bootstrap interval, seed 42 | Unit test |
| AC-4 | Matched and no-match sentences are reported separately with the match share | Fixture run |
| AC-5 | Six challenge sets of at least 100 sentences each, as listed in ramt-evaluate | Files and notes |
| AC-6 | Human rating sheet export hides the system and shuffles order | Inspect export |

## 9. Constraints, risks, open questions
- METEOR has little Kannada support; report it but rest no claim on it.
- Who are the Kannada raters, and how many sentences can they rate?
- IN22 access granted 2026-12-10; FLORES-200 is CC-BY-SA-4.0. Corpus text is not committed.

## Change log
| Date | Change | Approved by |
|---|---|---|
| 2026-12-24 | Approved, with: matched = at least one accepted example; BERTScore model named; `accepted` typed as bool | Amit A Sabnis |
