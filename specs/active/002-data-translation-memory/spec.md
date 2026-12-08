---
id: SPEC-002
title: Data and translation memory
type: component
status: draft
owner: Niranjan Sudhakar
depends_on: []
created: 2026-12-07
---

## 1. Problem
There is no clean English-Kannada data, split or translation memory, so nothing can be retrieved, trained or scored.

## 2. Goal and non-goals
**Goal:** leakage-free splits, a TM database and a matching FAISS index.
**Non-goals:** other languages, collecting new translations, retrieval ranking (SPEC-003).

## 3. Background
`diagrams/code/offline-tm-diagram2.uml`, `er-diagram-diagram6.uml`, ramt-data skill. FLORES-200 is evaluation only, although the offline diagram lists it as a source: the diagram needs correcting.

## 4. Approach
SQLite (no server to run; PostgreSQL only if deployment needs it). LaBSE vectors of the English side in a FAISS HNSW index with 8-bit scalar quantization. Samanantar first, BPCC if more domain coverage is needed.

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| Out | `data/processed/{train,gate_train,gate_dev,val,test}.jsonl` | `id, source_text, target_text, domain, corpus_source` | 003, 004, 005, 006 |
| Out | `data/tm_store/tm.db`, table `translation_memory_entry` | Fields as in the ER diagram | 003, 007 |
| Out | `data/tm_store/tm.index` | FAISS, inner product, IDs equal `faiss_vector_id` | 003, 007 |
| Out | `data/manifests/<name>.json` | Provenance as in ramt-data | All |

Proposed sizes: TM 500,000; train 100,000; gate_train 5,000; gate_dev 1,000; val 2,000; test 2,000. All disjoint.

## 6. Behaviour and edge cases
Drop empty, wrong-script and badly length-mismatched pairs. Keep one copy of duplicates. Domain is `general` when unknown. A rebuild from the same inputs and seed gives the same splits.

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | One command builds splits, database and index from raw data | Run on the fixture sample |
| AC-2 | Zero normalized-text overlap between any two splits, TM, FLORES-200 and IN22 | Overlap test |
| AC-3 | Database rows equal index vectors and every ID resolves | Mapping test |
| AC-4 | Recall@10 against exact search ≥ 0.95 on 1,000 queries | Recall script |
| AC-5 | At most 5 misaligned pairs in 100 random TM pairs | Hand check, recorded |
| AC-6 | Manifest lists licence, counts per step, seed and hashes | Read manifest |

## 9. Constraints, risks, open questions
- Do the chosen corpora carry domain labels? If not, choose between corpus-of-origin labels and a classifier, and report its accuracy.
- LaBSE encoding of 500,000 sentences needs a GPU or several hours on CPU.
- Check each corpus licence before use.

## Change log
| Date | Change | Approved by |
|---|---|---|
