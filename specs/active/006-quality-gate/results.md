# SPEC-006 Results

| AC | State | Evidence |
|---|---|---|
| AC-1 | Met | [literature.md](literature.md) and spec section 3 |
| AC-2 | Not started | Needs the SPEC-005 predictions |
| AC-3 | Review 2 | |
| AC-4 | Met with stand-in models; repeat with the trained gate | Below |
| AC-5 | Review 2 | |

## Task 1: features and `QualityGate` (2026-12-24)

`python -m pytest tests/gate -q`: 39 passed.

Decision time on the laptop CPU, 1,000 `decide` calls after a warm-up, 5 matches each. The models have the planned type and size but were fitted on made-up data, so this shows speed only, not quality.

| Model | Median | 95th percentile | Limit |
|---|---|---|---|
| Logistic regression | 0.20 ms | 0.23 ms | 10 ms |
| Gradient boosting | 0.15 ms | 0.19 ms | 10 ms |
