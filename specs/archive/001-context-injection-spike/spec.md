---
id: SPEC-001
title: Context injection spike
type: spike
status: done
owner: Amit A Sabnis
depends_on: []
created: 2026-12-07
---

## 1. Problem
The design places a Kannada example in the input of `indictrans2-en-indic-dist-200M`. It is unverified that the encoder can represent it. Every later spec depends on the answer.

## 2. Goal and non-goals
**Goal:** choose how a retrieved example reaches the model.
**Non-goals:** production code, a full training run, retrieval quality (examples are picked by hand or by simple similarity).

## 3. Background
`diagrams/code/online-translation-workflow-diagram3.uml` (compose input, script unification, tokenize). The model repository has separate source and target vocabularies: [files](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M/tree/main).

## 4. Approach
Test in this order and stop at the first that passes section 7:

| Option | Idea | Trade-off |
|---|---|---|
| A | Concatenate English and Kannada example into the source (current diagrams) | Matches the design; encoder may not know Kannada |
| B | Give the Kannada example to the decoder as a prefix before the query translation | Uses the Kannada vocabulary; needs custom training and generation |
| C | Use only terms from the example as decoding constraints | Needs no training; narrower benefit, needs term alignment |

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| Out | Decision record | `specs/archive/001-context-injection-spike/results.md` | Consumed by SPEC-005 |

## 6. Behaviour and edge cases
Check long examples that push the query past the length limit, numbers and names, and both native Kannada and Devanagari-mapped forms.

## 7. Experiment design
- **Hypothesis:** at least one option lets a close example change the output towards the reference.
- **Data:** 200 held-out Samanantar pairs, disjoint from the example pool and the training rows, each with a retrieved example scoring 0.75 or higher; 50 of them marked by hand as useful or not (29 useful). The marks are not a pass bar: they split the analysis, to see whether gains concentrate on examples a person judges useful. Spike only, never the final test set. FLORES-200 stays for final evaluation.
- **Step 1, tokens:** encode and decode the Kannada text as source and as target; report unknown-token and round-trip error rates.
- **Step 2, learning:** overfit 32 examples, then a short LoRA trial.
- **Metrics:** chrF++ with close example, with random example, and without.
- **Reject an option if:** it cannot overfit, or the close example does not beat the random one on held-out pairs.
- **Time box:** 7 days.

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | Unknown-token and round-trip error rates reported for native and Devanagari Kannada on both sides | Script output in `results.md` |
| AC-2 | Untuned baseline chrF++ recorded on the 200 pairs | Same |
| AC-3 | Each tried option has close, random and no-example scores | Same |
| AC-4 | One option chosen, or all rejected with a stated next step | Decision section, approved by Amit |

## 9. Constraints, risks, open questions
- Training runs on the team lead's laptop: RTX 5060 Laptop GPU (8 GB), 16 GB RAM. The NPU is not used.
- The model download may need accepting terms on Hugging Face.
- The IndicTrans toolkit may be hard to install on Windows; `.venv` is Python 3.14 and may need to be 3.11.
- If all options fail, the novelty needs a different backbone: decide before 005 starts.

## Change log
| Date | Change | Approved by |
|---|---|---|
| 2026-12-08 | Approved | Amit A Sabnis |
| 2026-12-08 | Held-out set changed from FLORES-200 dev to Samanantar: only 7 of 997 FLORES dev sentences have an example scoring 0.7 or higher in the pool (Task 3) | Amit A Sabnis |
| 2026-12-09 | Spot-check bar (40 of 50) dropped: 29 of 50 judged useful, and no score or overlap cutoff raises the rate. The 200 rows are kept (all far closer than random examples); the marks become a split in the AC-3 analysis | Amit A Sabnis |
| 2026-12-10 | Option A: an example that does not fit in 256 tokens whole is dropped (baseline input), not cut; a half-cut Kannada side no longer matches its English (2.8% of training rows) | Amit A Sabnis |
| 2026-12-10 | Option A failed as run (close − random +0.72, interval [−0.75, +2.36]), confounded by a data bug. One corrected rerun of A, fixed before it runs: (1) quote cleaning as SPEC-002 section 6 on training, held-out and example text; (2) 5,000 new training rows, disjoint from pool and held-out, each with an example scoring 0.75 or higher, 10% of them given no example (seed 42); (3) held-out enlarged to 600 rows (the existing 200 plus 400 more from the same qualifying candidates, seed 42); (4) same model, LoRA, lr 2e-4, 3 epochs, decoding. Pass rule unchanged: close beats random with the 95% interval above 0. If it fails, go to option B | Amit A Sabnis |
| 2026-12-24 | Corrected rerun passed. AC-4: option A chosen. Without an example the untuned model translates (adapter off). Spike done | Amit A Sabnis |
