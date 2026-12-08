---
name: ramt-data
description: Use when downloading, cleaning, normalizing, deduplicating or splitting English-Kannada corpora, building or updating the translation memory database or FAISS index, or checking data quality and leakage.
---

# RAMT Data

**Core rule:** a data problem does not crash, it produces believable wrong scores. Check the data, don't assume it.

Workflow reference: `diagrams/code/offline-tm-diagram2.uml`. Schema: `er-diagram-diagram6.uml`.

## Pipeline order

Load → Unicode NFC and cleaning → remove invalid pairs → deduplicate → split → assign IDs, domain, corpus source → store in TM database → encode English with LaBSE → L2-normalize → build FAISS index → validate ID mapping.

## Splits and leakage

- Split **before** building the TM. The TM is built from its own pool and never contains validation or test pairs.
- FLORES-200 and IN22 are evaluation only: never in training data or the TM, even though the offline diagram lists FLORES-200 as a TM source.
- Check overlap on normalized text (lowercase, collapsed whitespace, stripped punctuation), against both English and Kannada sides.
- Also report near-duplicates between test and TM. If they are kept, report results with and without them.
- Use `seed=42`.

## Checks to run and record

| Check | Fails when |
|---|---|
| Script ratio | Target is not mostly Kannada script, or source not mostly Latin |
| Length and length ratio | Empty, or ratio outside the spec's bounds |
| Duplicates | Any exact duplicate remains |
| Alignment sample | A person reads 100 random pairs and finds misaligned ones above the spec's limit |
| Overlap | Any evaluation pair is in train or TM |
| ID mapping | Database rows ≠ index vectors, or a `faiss_vector_id` has no row |
| Index recall | Recall@k against exact (flat) search is below the spec's target |

## Provenance

Each dataset build writes a JSON manifest next to the output: source, version, licence, filters, row counts before and after each step, seed, code commit, file hashes. Corpora and indexes are not committed; manifests and a small fixture sample are (put them outside the ignored `data/raw/` and `data/processed/`, e.g. `data/manifests/`).

Changing the embedding model or normalization means re-encoding and rebuilding the whole index.
