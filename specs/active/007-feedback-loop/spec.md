---
id: SPEC-007
title: Correction feedback loop
type: component
status: draft
owner: Sujit Lakshman B
depends_on: [SPEC-002, SPEC-008]
created: 2026-12-07
---

## 1. Problem
A wrong translation stays wrong: users cannot teach the system without retraining.

## 2. Goal and non-goals
**Goal:** approved corrections become retrievable TM entries.
**Non-goals:** automatic approval, user accounts, online model training.

## 3. Background
Use cases "Maintain Bilingual Corpus" and "Build / Update FAISS Index" in `use-case-diagram4.uml`.

## 4. Approach
Corrections wait in a separate table until an administrator approves them. Approval adds a TM row and adds its vector to the index. Writing straight into the TM is rejected: one bad entry would be reused.

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| In | `POST /corrections` | `request_id, corrected_text` | 008 UI |
| In | `POST /corrections/{id}/approve` or `/reject` | Administrator token | 008 |
| Out | Table `correction` | `id, request_id, source_text, target_text, status, created_at, reviewed_at` | New: add to ER diagram |
| Out | TM entry | `corpus_source = "user_correction"` | 003 |

## 6. Behaviour and edge cases
Reject empty or non-Kannada corrections and over-length text. An approved correction for an existing source replaces the older correction, not the corpus entry. If the index update fails, the TM row is not committed. Evaluation runs always exclude `user_correction` entries.

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | A pending or rejected correction is never retrieved | Test |
| AC-2 | After approval, the same English sentence retrieves it at rank 1 without restart | Test |
| AC-3 | After restart, database and index still match | Test |
| AC-4 | Evaluation retrieval excludes corrections | Test |

## 9. Constraints, risks, open questions
- Is HNSW incremental adding enough, or is a periodic rebuild needed? Measure recall after 10,000 adds.
- Corrections may contain personal data; the demo should say they are stored.

## Change log
| Date | Change | Approved by |
|---|---|---|
