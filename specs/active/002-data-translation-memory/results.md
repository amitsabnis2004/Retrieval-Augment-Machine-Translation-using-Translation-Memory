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
| BPCC MASSIVE | 12 | 6 |
| BPCC ILCI, Wiki and Daily | 74 | 3 (4%) |

- Filters built on our own translation are only a little better (AUC 0.57 to 0.69) and reach 4% wrong only by dropping 88% of the pairs. They would also favour the untuned model if used on `val` or `test`.

### What dropping Samanantar would cost

Share of 2,000 sentences with an example at 0.75 or higher in a 50,000-pair TM (one sample, seed 42):

| Sources | Share | Unique pairs at 0.75 or higher |
|---|---|---|
| All, as planned | 28% | 267,953 |
| ILCI, Wiki, Daily, MASSIVE | 16% | 106,581 |
| ILCI, Wiki, Daily | 10% | 95,070 |

SPEC-005 needs at least 2,500 training sentences with a close example, so the human sources alone are too few at 10,000 training rows.

### Follow-up sheet, not marked yet

`python -m src.data.check_sheets --scale review1 --recheck` wrote `data/checks/recheck.csv`: 100 new pairs, namely 40 Samanantar at 0.85 to 0.90, 40 Samanantar at 0.90 or higher, 20 MASSIVE at 0.75 or higher.
