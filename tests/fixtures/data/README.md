# Test fixture for SPEC-002

Small stand-in for the real corpora. Generated once with seed 42; do not edit by hand.

| File | Content | Source and licence |
|---|---|---|
| `daily/kan_Knda.tsv` | 900 real English-Kannada pairs plus injected rows (below), same layout as `ai4bharat/BPCC` `daily/kan_Knda.tsv` (columns `src_lang`, `tgt_lang`, `src`, `tgt`) | BPCC-H-Daily, CC-BY-4.0. Attribution: "BPCC, AI4Bharat". |
| `eval/flores/dev/*.dev` | 5 FLORES-200 dev sentences, English and Kannada | FLORES-200, CC-BY-SA-4.0 (NLLB Team, Meta). |
| `eval/in22/IN22-Gen.tsv` | 5 invented sentences standing in for IN22-Gen (the real set is gated); not real IN22 text | Written for this repo, no licence restriction. |
| `injected.json` | Counts of injected rows, the row after each malformed line, and the 10 evaluation sentences | Test metadata. |

Injected rows in `daily/kan_Knda.tsv` (995 well-formed rows in total): 20 exact duplicates, 20 near-duplicates (upper case, punctuation changed), 20 wrong-script (Hindi target), 20 length-mismatched, 5 empty, 5 FLORES dev sentences, 5 IN22 stand-in sentences. Plus 3 malformed lines (3 columns, 5 columns, 1 field) that loaders must skip and count.
