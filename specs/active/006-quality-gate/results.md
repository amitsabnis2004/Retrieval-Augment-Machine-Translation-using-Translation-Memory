# SPEC-006 Results

| AC | State | Evidence |
|---|---|---|
| AC-1 | Met | [literature.md](literature.md) and spec section 3 |
| AC-2 | Met: reported before the gate was scored | Task 2 below |
| AC-3 | Review 2 | |
| AC-4 | Met: 0.17 ms with the trained gate (95th percentile, limit 10 ms) | Task 3 below |
| AC-5 | Review 2 | |

## Task 1: features and `QualityGate` (2026-12-24)

`python -m pytest tests/gate -q`: 39 passed.

Decision time on the laptop CPU, 1,000 `decide` calls after a warm-up, 5 matches each. The models have the planned type and size but were fitted on made-up data, so this shows speed only, not quality.

| Model | Median | 95th percentile | Limit |
|---|---|---|---|
| Logistic regression | 0.20 ms | 0.23 ms | 10 ms |
| Gradient boosting | 0.15 ms | 0.19 ms | 10 ms |

## Task 2: labels and room for a gate (2026-12-31)

Model: `lora-r2`. "Usable" means the model could take the example. Fallback: the trained model without an example.

| | `gate_train` | `gate_dev` |
|---|---|---|
| Rows | 5,000 | 1,000 |
| Usable | 4,162 | 780 |
| Example better, by more than 0 / 2 / 5 points | 21.3% / 13.9% / 8.2% | 24.5% / 14.2% / 7.6% |

On `gate_dev` the example helps in 191 sentences, changes nothing in 364 and hurts in 225.

| `gate_dev`, chrF++ | Never | Always | Perfect choice | Room |
|---|---|---|---|---|
| Fallback: trained model without an example | 50.51 | 49.43 | 51.28 | **0.77** |
| Fallback: untuned model | | | | 2.47 |

"Room" is the perfect choice minus the best fixed policy. **0.77 is below 1, so the stop rule in the spec is met.** The gate was still trained as a Review 1 prototype (change log, 2026-12-31). The larger room with the untuned fallback comes mostly from choosing between two models, not from the examples.

## Task 3: the trained gate (2026-12-31)

Chosen on `gate_dev`: gradient boosting, margin 2, probability threshold 0.25. Settings and grid: `runs/2026-12-24-lora-r2/gate/`. Scores: `results/2026-12-24-lora-r2-val-gate/`.

| Policy on 2,000 `val` sentences | chrF++ | Uses an example | Worse than the fallback |
|---|---|---|---|
| Never | 57.36 | 0% | 0% |
| Always | 55.58 | 83.7% | 27.9% |
| Similarity cutoff 0.71 (chosen on `gate_dev`) | 57.23 | 9.9% | 2.2% |
| Rules | 57.36 | 5.2% | 0.8% |
| **Learned gate** | **57.36** | **1.05% (21 sentences)** | **0.3%** |
| Perfect choice (upper bound) | 58.29 | 19.1% | 0% |

| Learned gate minus | chrF++, 95% interval | Reading |
|---|---|---|
| **Never (main result)** | **0.00 [−0.01, +0.01]** | **No gain** |
| Always | +1.78 [+1.42, +2.15] | Clear gain |
| Similarity cutoff | +0.13 [+0.01, +0.27] | Small gain in chrF++, none in BLEU |
| Rules | 0.00 [−0.04, +0.05] | No difference |

**The learned gate does not beat the best simple policy, which is never using an example.** It has learned to skip almost every example. That protects the translation from bad examples, but it finds almost none of the 0.93 points a perfect choice would add.

- On the 21 sentences where it uses the example, 4 get better, 6 get worse and 11 stay the same: −0.02 [−1.43, +1.49].
- Its probabilities are low: half are below 0.14 and 1% are above 0.26. The signals say little about whether an example will help.
- Weights: similarity 0.34, gap to the second match 0.32, sentence length 0.14, length ratio 0.10, word overlap 0.09, the rest about 0.
- 19 of the 21 accepted examples have a similarity between 0.50 and 0.59, which is weak, so the choice looks closer to noise than to a rule. "lower the volume please" is the one clear success (+29 points).
- **Seen before on `val`:** never, always, the cutoffs and the perfect choice were already scored there in SPEC-005. Only the learned gate was new.
- **Decision time** with the trained gate, laptop CPU, 1,000 real `val` sentences: median 0.15 ms, 95th percentile 0.17 ms.

These numbers are preliminary (AC-3 and AC-5 are Review 2). They do not support the hypothesis for this model and data.
