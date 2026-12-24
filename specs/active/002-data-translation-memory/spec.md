---
id: SPEC-002
title: Data and translation memory
type: component
status: in-progress
owner: Niranjan Sudhakar
depends_on: []
created: 2026-12-07
---

## 1. Problem
There is no clean English-Kannada data, split or translation memory, so nothing can be retrieved, trained or scored.

## 2. Goal and non-goals
**Goal:** leakage-free splits, a TM database and a matching FAISS index, built by one command at two scales (Review 1 and Review 2).
**Non-goals:** other languages, collecting new translations, retrieval ranking (SPEC-003), the out-of-domain evaluation sets FLORES-200 and IN22 (SPEC-004; this spec only guarantees no overlap with them), a domain classifier (decided for Review 2).

## 3. Background
`diagrams/code/offline-tm-diagram2.uml`, `er-diagram-diagram6.uml`, ramt-data skill. FLORES-200 is evaluation only, although the offline diagram lists it as a source: the diagram needs correcting.

SPEC-001 findings that shape this spec:
- Samanantar is mined, and some pairs are not translations of each other (e.g. "Do not eat." paired with unrelated slang), so an alignment filter is needed.
- FLORES-200 (Wikipedia-style) found a close example in a 50,000-pair Samanantar pool for only 7 of 997 sentences. BPCC-H-Wiki adds Wikipedia-style human translations.

## 4. Approach

**Sources** (BPCC files checked on [huggingface.co/datasets/ai4bharat/BPCC](https://huggingface.co/datasets/ai4bharat/BPCC) on 2026-12-10; gated, auto-approved on accepting terms):

| `corpus_source` | Data | Licence (from the BPCC README) |
|---|---|---|
| `samanantar` | `ai4bharat/samanantar`, config `kn` (mined) | CC0 |
| `bpcc_wiki` | BPCC `wiki/kan_Knda.tsv` (human, Wikipedia) | CC-BY-4.0 |
| `bpcc_daily` | BPCC `daily/kan_Knda.tsv` (human, everyday use) | CC-BY-4.0 |
| `bpcc_ilci` | BPCC `ilci/kan_Knda.tsv` (human, health and tourism) | CC0 |
| `bpcc_massive` | BPCC `massive/kan_Knda.tsv` (human, assistant commands) | CC0 |

**Pipeline:** load → clean (filters in section 6) → alignment filter → deduplicate → remove anything in FLORES-200 or IN22 → split → TM database → LaBSE vectors → FAISS index → manifest.

**Alignment filter:** cosine of LaBSE vectors of the English and the Kannada side (both normalized). Pairs below the cutoff of their source are dropped; `val` and `test` also need at least 0.80. A single cutoff of 0.75 failed the hand check (results.md, Task 7), so the cutoff is set per source:

| Source | Cutoff |
|---|---|
| `bpcc_ilci`, `bpcc_wiki`, `bpcc_daily` | 0.75 |
| `samanantar` | 0.85 if both its groups in the second hand check pass; 0.90 if only the group from 0.90 passes; otherwise not used |
| `bpcc_massive` | 0.75 if its group passes; otherwise not used |

The second hand check is `data/checks/recheck.csv`: Samanantar 0.85 to 0.90 (40 pairs), Samanantar from 0.90 (40), MASSIVE from 0.75 (20). A group passes if at most 5% is wrong: at most 2 of 40, or 1 of 20. This was fixed before marking. **Result (2026-12-24): all three groups failed, so Samanantar and MASSIVE are not used.** The build refuses to run while a cutoff is undecided.

**Splits:** one random split (seed 42) of the cleaned pool, stratified by `corpus_source`, so every split holds the same mix of sources. `val` and `test` are the **in-domain** sets; FLORES-200 and IN22 are the out-of-domain sets in SPEC-004.

**Storage:** SQLite (no server to run; PostgreSQL only if deployment needs it). LaBSE vectors of the English side, normalized, in a FAISS HNSW index with 8-bit scalar quantization, inner product.

**Domain:** `domain` is `general` for every row in Review 1. `corpus_source` keeps the origin, and BPCC-H-Wiki's `domain.txt` is kept in the raw manifest, so a Review 2 decision (corpus labels, Wiki domains or a classifier) needs no rebuild of the raw data.

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| Out | `data/processed/{train,gate_train,gate_dev,val,test}.jsonl` | One JSON object per line: `id` str, `source_text` str, `target_text` str (native Kannada), `domain` str, `corpus_source` str, `align_score` float | 003, 004, 005, 006 |
| Out | `data/tm_store/tm.db`, table `translation_memory_entry` | `id` TEXT (UUID) primary key; `faiss_vector_id` INTEGER unique; `source_text` TEXT; `target_text` TEXT; `source_lang` TEXT (`eng_Latn`); `target_lang` TEXT (`kan_Knda`); `domain` TEXT; `corpus_source` TEXT; `created_at` TEXT (ISO 8601 UTC) | 003, 007 |
| Out | `data/tm_store/tm.index` | FAISS `IndexHNSWSQ` (8-bit), inner product on normalized LaBSE vectors; vector ID equals `faiss_vector_id` | 003, 007 |
| Out | `data/manifests/<scale>.json` | Provenance as in ramt-data: sources, licences, download date, counts after each step, thresholds, seed, file hashes | All |

Command: `python -m src.data.build --scale review1|review2`.

| Split | `review1` | `review2` |
|---|---|---|
| TM | 60,000 | 500,000 |
| train | 22,000 | 100,000 |
| gate_train | 5,000 | 5,000 |
| gate_dev | 1,000 | 1,000 |
| val | 2,000 | 2,000 |
| test | 2,000 | 2,000 |

Samanantar rows read: the first 210,000 for `review1` and 1,860,000 for `review2`. All splits and the TM are disjoint. If a source runs out, the manifest records the shortfall; sizes are not met by relaxing filters.

## 6. Behaviour and edge cases
- **Empty:** drop a pair if either side is empty after stripping.
- **Wrong script:** drop if under 90% of the Kannada side's letters are Kannada (U+0C80 to U+0CFF), or if the English side contains any Kannada letter.
- **Length mismatch:** drop if the character length ratio Kannada / English is outside 0.5 to 3.0.
- **Unicode:** store both sides in NFC, so a composed Kannada vowel sign is one character, not two. IDs do not change. On the 330,235 scored `review1` pairs: 25,544 (7.7%) corrected, most in `bpcc_ilci` (17.2%); 23 then fail a filter. The manifest counts them as `nfc_changed`.
- **Quotes:** collapse runs of two or more `"` into one (CSV-escaping left in Samanantar, e.g. `"""`); if a side then has an odd number of `"`, remove a leading or else trailing one. Drop the pair (`quote_mismatch`) if only one side contains `"`. On 5,000 Samanantar pairs: 176 repaired, 149 (3%) dropped.
- **Duplicates:** normalize as in `spikes/001/data.py` (`normalize`: NFC, lowercase, punctuation to spaces, collapsed whitespace). Keep one copy per normalized English text.
- **Leakage:** exact match after normalization of either side, against FLORES-200 (dev and devtest), IN22-Gen and IN22-Conv, and between any two splits or a split and the TM. Near matches (e.g. "BJP has won 104 seats." and "The BJP has won 104 seats.") are allowed: they are the fuzzy matches a TM is for.
- **Unknown domain:** `general`.
- **Rebuild:** the same inputs, scale and seed give identical splits, database and index (byte-identical JSONL; same IDs).

## 7. Experiment design
Not an experiment. Threshold choice is covered by AC-5.

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | One command builds splits, database and index from raw data | Run on `tests/fixtures/data/` (about 1,000 pairs including duplicates, wrong-script rows, a FLORES sentence and an IN22 sentence); all filters fire as expected |
| AC-2 | Zero normalized-text overlap between any two splits, TM, FLORES-200 and IN22 | Overlap test on the built data |
| AC-3 | Database rows equal index vectors and every `faiss_vector_id` resolves | Mapping test |
| AC-4 | Recall@10 against exact search ≥ 0.95 on 1,000 queries | Recall script |
| AC-5 | At most 5 misaligned pairs in 100 random TM pairs, and at most 3 in 100 random `test` pairs | Hand check, recorded in `results.md` |
| AC-6 | Manifest lists sources, licences, counts per step and per `corpus_source`, thresholds, seed and hashes | Read manifest |

## 9. Constraints, risks, open questions
- BPCC, IN22-Gen and IN22-Conv are gated: access granted to Amit's account on 2026-12-10 (token in `.env`). IN22-Gen has 1,024 and IN22-Conv 1,503 test sentences, columns `eng_Latn`, `kan_Knda`.
- CC-BY-4.0 (BPCC-H Wiki and Daily) requires attribution: cite BPCC in the report and the web page.
- LaBSE on the GPU encoded 55,000 sentences in about a minute in SPEC-001; Review 2 reads about 1.8 million Samanantar rows and encodes about 3.9 million sentences (both sides for the alignment filter), roughly 40 to 60 minutes.
- Samanantar mined pairs are noisy; if AC-5 fails at 0.75, raise the threshold (never relax AC-5).
- BPCC-H may share sentences with IN22, since both use Wikipedia; AC-2 removes exact overlaps.

## Change log
| Date | Change | Approved by |
|---|---|---|
| 2026-12-10 | Review revisions: Review 1 and Review 2 scales; BPCC-H (Wiki, Daily, ILCI, MASSIVE) added with Samanantar; LaBSE alignment filter; numeric filters; field types; leakage rule defined as exact normalized match; in-domain `val`/`test` with FLORES-200 and IN22 out-of-domain (SPEC-004); `domain` = `general` for Review 1; Amit builds it for Review 1 | Amit A Sabnis |
| 2026-12-10 | Approved | Amit A Sabnis |
| 2026-12-10 | Quote rule added (Samanantar CSV-escaped quotes found in SPEC-001: they made the model emit stray quotes); Review 2 encoding estimate corrected | Amit A Sabnis |
| 2026-12-24 | Unicode rule added: text is stored in NFC. Two-character vowel signs look the same but lower chrF++ (found while checking SPEC-004) | Amit A Sabnis |
| 2026-12-24 | The 0.75 threshold failed the hand check (19 of 100 wrong). Cutoffs per source with a second hand check and pass limits fixed beforehand; Review 1 TM 50,000 to 90,000 pairs, so more sentences find a close example; Samanantar rows read stay at 210,000 | Amit A Sabnis |
| 2026-12-24 | Second hand check: 13 of 40, 9 of 40 and 6 of 20 wrong, so Samanantar and MASSIVE are not used (rule above). The 90,000-pair TM no longer fits; new sizes are in the last row | Rule approved by Amit A Sabnis |
| 2026-12-24 | The sheets still to come, including AC-5, are marked by a separate Opus agent instead of by hand, and reported as model-marked. The AC-5 limits do not change | Amit A Sabnis |
| 2026-12-24 | Review 1 sizes: TM 90,000 to 60,000 pairs, train 10,000 to 22,000, because only 97,464 usable pairs remain. The other splits are unchanged | Amit A Sabnis |
| 2026-12-24 | AC-5 failed (12 of 100 TM pairs and 5 of 100 `test` pairs wrong, marked by an Opus agent). The data is used for Review 1 anyway; AC-5 stays recorded as failed, its limits are unchanged, and the error rate is stated with the results | Amit A Sabnis |
