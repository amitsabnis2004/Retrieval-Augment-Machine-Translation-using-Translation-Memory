---
id: SPEC-005
title: Context-aware LoRA adapter
type: experiment
status: in-progress
owner: Amit A Sabnis
depends_on: [SPEC-001, SPEC-002, SPEC-003, SPEC-004]
created: 2026-12-07
---

## 1. Problem
The untuned model is not trained to use a retrieved example.

## 2. Goal and non-goals
**Goal:** an adapter that benefits from good examples without being badly hurt by poor ones.
**Non-goals:** full fine-tuning, other languages, deciding when to use context (SPEC-006).

## 3. Background
Injection method: source concatenation, chosen in [SPEC-001](../../archive/001-context-injection-spike/results.md). There, on 600 held-out rows, a close example beat a random one (+1.31 chrF++) but not the untuned model (−0.22, not significant). ramt-train skill.

## 4. Approach
LoRA (start r=16, alpha=32) on attention projections, trained on examples whose context comes from SPEC-003, mixed with no-context and random-context examples. Full fine-tuning is rejected for cost and forgetting.

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| In | Splits and retriever | 002, 003 | |
| Out | `TranslationService.translate(text, matches=[])` | Returns `str`; empty `matches` gives the baseline path | 006, 008 |
| Out | `runs/<date>-<name>/` and adapter weights | As in ramt-train | 006, 008 |

## 6. Behaviour and edge cases
An example that does not fit whole with the query in 256 tokens is dropped, never cut; the query is never cut. With no usable example the trained model translates the sentence alone (changed 2026-12-24, results.md Task 3b).

IndicTransToolkit replaces long numbers, dates, emails and links with placeholders. The model's own spellings of a placeholder (such as `ऐ. डि. 1`) are recognised when the text is restored, for every system including the baseline. A sentence that needs a placeholder (0.9% of pairs) is always translated by the untuned model without an example, and is left out of training.

## 7. Experiment design
- **Hypothesis:** retrieved context with the adapter beats the untuned baseline on sentences that have matches.
- **Systems:** baseline; adapter without context; adapter with retrieved context; adapter with random context.
- **Data:** train on `train`, tune on `val`, report once on `test`, FLORES-200, IN22 and challenge sets.
- **Metrics:** SPEC-004.
- **Reject if:** retrieved context does not beat random context on matched sentences.
- **Time box:** 3 weeks.

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | Pre-run checks in ramt-train pass | Recorded outputs |
| AC-2 | All four systems scored on every set | Result files |
| AC-3 | Retrieved context beats random context in chrF++ on matched sentences, with the bootstrap interval above 0 | SPEC-004 comparison |
| AC-4 | With the adapter attached, asking for the untuned model gives output identical to a separately loaded untuned model (until 2026-12-24: empty `matches` did) | Test |

## 9. Constraints, risks, open questions
- Compute: RTX 5060 Laptop GPU (8 GB), 16 GB RAM. Batch size and sequence length are set from a measured trial run.
- If context helps very few sentences, SPEC-006 has little to learn: check this first on `val`.

## Change log
| Date | Change | Approved by |
|---|---|---|
| 2026-12-24 | Approved | Amit A Sabnis |
| 2026-12-24 | An example counts as close in training from 0.65 instead of 0.75, and Review 1 trains on 22,000 pairs instead of 10,000: with human-translated sources only, too few sentences reach 0.75. SPEC-001 tested examples from 0.75 only, so examples between 0.65 and 0.75 are untested | Amit A Sabnis |
| 2026-12-24 | One retraining (run `lora-r2`) after `lora-r1` missed the pass rule: every row trains with the first match the retriever finds, whatever its score (from the floor of 0.5), with 5% random and 5% no example. The pass rule stays: retrieved beats random on `val` rows from 0.75, interval above 0. If it fails again, tuning stops for Review 1 | Amit A Sabnis |
| 2026-12-24 | When no example is used, the trained model translates instead of the untuned one, **if** it again beats the untuned model without examples (interval above 0) after the retraining. Until then the untuned model stays | Amit A Sabnis |
| 2026-12-24 | `lora-r2` missed the pass rule too, so tuning stops for Review 1. The trained model without an example beat the untuned one (+2.34 [+1.95, +2.72]), so the approved fallback change is in force and AC-4 is reworded to match | Follows from the two rows approved by Amit A Sabnis |
| 2026-12-31 | Fifth system for comparison only: `untuned_retrieved`, the untuned model given the same example as `retrieved`; without a usable example, the untuned model alone. The application does not use it | Amit A Sabnis |
| 2026-12-24 | Placeholder rules added to section 6: numbers, dates and links were being lost (results.md, Task 1) | Amit A Sabnis |
