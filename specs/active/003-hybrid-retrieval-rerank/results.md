# SPEC-003 results

## Task 3: check on the real translation memory (2026-12-24)

Review 1 TM of 60,000 pairs; examples written by `python -m src.models.examples` (`search(text, k=5)`, floor 0.5).

### Share of sentences whose first match reaches a score

| Set | Sentences | 0.50 | 0.65 | 0.75 | 0.85 |
|---|---|---|---|---|---|
| train | 22,000 | 89.0% | 18.0% | 7.8% | 2.9% |
| gate_train | 5,000 | 88.7% | 16.8% | 7.0% | 3.0% |
| gate_dev | 1,000 | 81.3% | 15.2% | 7.0% | 3.1% |
| val | 2,000 | 89.5% | 18.7% | 7.5% | 2.8% |

No sentence is offered its own pair as an example (compared after normalization, all five matches).

### 20 `val` sentences read (10 random, 10 with a first match from 0.65; seed 42)

- From about 0.80 the first match is often a near paraphrase: "can you create new list for me" finds "could you create a new list for me" (0.99).
- Between 0.65 and 0.80 it is usually the same topic or sentence pattern with other facts: "Delhi has one of India's largest and fastest growing retail industries" finds "Delhi has one of India's largest bus transport systems" (0.75). Useful wording, wrong content: this is what the gate has to judge.
- Between 0.50 and 0.65 it is mostly only a related topic.
- 3 of the 10 random sentences had no match above the floor.
- Ranking: with equal weights the first match is not always the most similar one. For a list of Bikaner sights, a Bikaner sentence at 0.67 comes before a Mysore one at 0.74, which is better. But "In what situation the food of the child may be cheap and nutritive?" gets a general question about child food before "receive cheap and nutritious food". In `val`, a match more than 0.05 closer than the first exists for 390 of the 1,623 sentences with at least two matches. The weights are fitted in Review 2.
