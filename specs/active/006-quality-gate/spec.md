---
id: SPEC-006
title: Learned quality gate and adaptive top-k
type: experiment
status: in-progress
owner: Amit A Sabnis
depends_on: [SPEC-003, SPEC-004, SPEC-005]
created: 2026-12-07
---

## 1. Problem
A similar example is not always a useful one. A fixed cutoff such as 0.75 cannot tell the difference. This is the project's novelty.

## 2. Goal and non-goals
**Goal:** predict, per sentence, whether using retrieved context will improve the translation.
**Non-goals:** retraining the translation model, a neural reranker, learning from user feedback.

## 3. Background
Full review: [literature.md](literature.md) (2026-12-24, limited web search). Closest work: [He et al. 2010](https://aclanthology.org/P10-1064.pdf) train a classifier that picks a translation-memory hit or machine translation per sentence; [Li et al. 2026](https://arxiv.org/html/2610.19528v1) learn when to retrieve for translation; [Tezcan et al. 2021](https://www.mdpi.com/2227-9709/8/1/7) use a fixed match-score threshold. The general idea is therefore not new. The difference: a small gate that decides, before translating, whether an IndicTrans2 model receives examples, for English to Kannada. No study of that setting was found. Do not claim "first".

## 4. Approach
1. For each `gate_train` sentence, translate with the retrieved example and without one, both with the trained model. The trained model without an example is the fallback whenever context is not used (SPEC-005, 2026-12-24).
2. Label 1 if sentence chrF++ improves by more than margin δ, else 0.
3. Train logistic regression and gradient boosting on the SPEC-003 signals of the top candidates.
4. At inference, use context only if the predicted probability passes a threshold chosen on `gate_dev`.

Adaptive top-k: high probability uses 1 example, middle uses up to 3, low uses none. Boundaries are tuned on `gate_dev`.

Rejected: fixed rules alone (no research claim); a neural gate on raw text (too little labelled data, slower).

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| In | Candidates with signals | SPEC-003 | |
| Out | `QualityGate.decide(text, matches)` | `use_context: bool, probability: float, selected: list` | 008 |
| Out | Gate labels | JSONL: `id, features, chrf_with, chrf_without, label` | Report |

## 6. Behaviour and edge cases
No candidates means no context and no model call for the gate. A missing gate file falls back to the fixed threshold and logs a warning.

## 7. Experiment design
- **Hypothesis:** the learned gate gives higher chrF++ than every fixed policy.
- **Policies:** never use; always use; best dense-score threshold; rules (score, numbers, names, domain); learned gate; oracle that picks the better output (upper bound).
- **Ablation:** drop each signal group; fixed k against adaptive k; fallback to the trained model without context, to separate the effect of the examples from the effect of the adapter.
- **Data:** `gate_train`, `gate_dev`, then once on `test` and challenge sets.
- **Metrics:** corpus chrF++ and BLEU, share of sentences using context, share made worse than baseline, latency.
- **Stop early if:** the oracle beats the best fixed policy by less than 1 chrF++ point on `gate_dev`; there is then nothing worth learning.
- **Reject if:** the learned gate does not beat the best fixed or rule policy with significance. Report that result honestly.
- **Time box:** 3 weeks.

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | Literature review lists the closest work and the difference | Section 3 updated |
| AC-2 | Label balance and oracle headroom reported before training the gate | `results.md` |
| AC-3 | All policies and ablations scored with intervals | SPEC-004 files |
| AC-4 | Gate adds ≤ 10 ms per sentence on CPU, excluding translation | Benchmark |
| AC-5 | Hypothesis accepted or rejected in writing | `results.md` |

## 9. Constraints, risks, open questions
- Sentence chrF++ is a noisy label; try δ values and have raters check a sample.
- Too few positive labels is possible; AC-2 exposes it early.
- In SPEC-001 a perfect choice gained 2.57 chrF++ over the best fixed policy with the untuned fallback, but 1.14 with the trained model as fallback. Part of the larger figure comes from choosing between two models, not from the examples.
- The class and ER diagrams need `QualityGate` and its decision added.

## Change log
| Date | Change | Approved by |
|---|---|---|
| 2026-12-24 | Approved | Amit A Sabnis |
| 2026-12-31 | The fallback and the "without" side of the labels are the trained model without an example, not the untuned model: against the untuned model the gate would get credit for the fine-tuning | Amit A Sabnis |
| 2026-12-31 | For Review 1 the gate is trained as a prototype even if the stop rule in section 7 (less than 1 chrF++ of room) is met. The room is reported first, and the result is compared with never using examples. The stop rule stays for Review 2 | Amit A Sabnis |
