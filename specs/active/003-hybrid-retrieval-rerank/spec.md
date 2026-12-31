---
id: SPEC-003
title: Hybrid retrieval and reranking
type: component
status: in-progress
owner: Gautam Kumar
depends_on: [SPEC-002]
created: 2026-12-07
---

## 1. Problem
Vector similarity alone ranks sentences with different names, numbers or terms as close matches.

## 2. Goal and non-goals
**Goal:** return ranked candidates, each with the signals needed to judge it.
**Non-goals:** deciding whether context is used (SPEC-006), a cross-encoder, a separate BM25 index.

## 3. Background
`online-translation-workflow-diagram3.uml`, `class-diagram-diagram7.uml` (`SemanticRetriever`). Exact matching and lexical reranking are not in the diagrams yet: add them once approved.

## 4. Approach
FAISS top 50 → floor filter → compute signals → weighted rerank → top 5. Chosen over a cross-encoder (slower, needs training) and a separate BM25 index (more storage; can be added if recall is the limit). Review 1 uses equal weights over the signals; weights and floor are tuned on val for Review 2.

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| In | TM database and index | SPEC-002 | |
| Out | `SemanticRetriever.search(text, k=5, domain=None)` | List, best first, of `entry_id: str, source_text: str, target_text: str, domain: str, dense_score: float, lexical_overlap: float, number_match: float, name_match: float, same_domain: bool, length_ratio: float, rerank_score: float, rank: int` | 005, 006, 008 |

Match scores are in 0 to 1. `number_match` and `name_match` are the share of the query's numbers or names found in the candidate, 1 when the query has none.

## 6. Behaviour and edge cases
Empty input returns an empty list. No candidate above the floor returns an empty list. Candidates equal to each other are returned once. Over-length input is truncated for embedding only, with a warning.

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | Returns the fields in section 5, ordered by `rerank_score` | Unit tests |
| AC-2 | A candidate with wrong numbers ranks below an otherwise equal one with right numbers | Unit test |
| AC-3 | On val, mean chrF++ of the top-1 candidate's Kannada against the reference is higher after reranking than with dense order | SPEC-004 comparison with significance |
| AC-4 | 95th percentile latency ≤ 200 ms per query on CPU with the full TM, including encoding | Benchmark, hardware recorded |

## 9. Constraints, risks, open questions
- AC-3 is a stand-in for usefulness; the real test is in SPEC-006.
- Names are detected with capitalization rules (no NER model); a sentence-initial capital alone is not a name.
- The 200 ms target is a proposal.

## Change log
| Date | Change | Approved by |
|---|---|---|
| 2026-12-24 | Approved, with: equal reranking weights for Review 1; names by capitalization rules | Amit A Sabnis |
