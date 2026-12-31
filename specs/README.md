# RAMT Specs

Novelty: a **learned quality gate** that decides, per sentence, whether retrieved translation-memory examples should be used (SPEC-006).

- `active/`: `draft`, `approved` or `in-progress`
- `archive/`: `done` or `superseded`

## Active

| Spec | Status | Owner | Depends on | Delivers |
|---|---|---|---|---|
| [002 Data and translation memory](active/002-data-translation-memory/spec.md) | in-progress | Niranjan | none | Splits, TM database, FAISS index |
| [003 Hybrid retrieval and reranking](active/003-hybrid-retrieval-rerank/spec.md) | in-progress | Gautam | 002 | Ranked candidates with signals |
| [004 Evaluation harness](active/004-evaluation-harness/spec.md) | in-progress | Sujit | 002 | Scores, significance, challenge sets |
| [005 Context-aware LoRA](active/005-context-lora/spec.md) | in-progress | Amit | 001, 002, 003, 004 | Model that uses examples |
| [006 Learned quality gate](active/006-quality-gate/spec.md) | in-progress | Amit | 003, 004, 005 | Use-or-skip decision and adaptive top-k |
| [007 Correction feedback loop](active/007-feedback-loop/spec.md) | draft | Sujit | 002, 008 | Approved corrections enter the TM |
| [008 API and web interface](active/008-api-web-ui/spec.md) | in-progress | Sujit | 003, 005 | FastAPI service and Next.js UI |
| [009 Run the app with Docker](active/009-containerised-app/spec.md) | in-progress | Amit | 003, 005, 006, 008 | The real app on any computer, without a GPU |

## Archive

| Spec | Final status | Date | Note |
|---|---|---|---|
| [001 Context injection spike](archive/001-context-injection-spike/spec.md) | done | 2026-12-24 | Examples go into the source text (option A). Fallback since 2026-12-24: the trained model without an example |

## Order

001 is done. 003 and 004 follow 002. Then 005, then 006. 008 can be built early against a stub model; 007 comes last.

## Reviews

These are this semester's two implementation reviews. `docs/review1` and `docs/review2` are last semester's planning reviews.

**Review 1 (about 2026-12-31), working prototype:** English in, Kannada out, in the web page, with the gate visibly using or skipping examples.
**Review 2, final system:** fully fine-tuned model, retrained gate and measured evidence for the novelty.

| Spec | Review 1 scope | Due | Review 2 scope | Due |
|---|---|---|---|---|
| 001 | Whole spike | AC-1 to 4 | | |
| 002 | TM of 60,000 pairs | AC-1 to 6 | Scale to 500,000 | AC-1 to 4, 6 again |
| 003 | Retrieval and reranking | AC-1, 2 | Tuning and latency | AC-3, 4 |
| 004 | Scoring and comparison | AC-1 to 4 | Challenge sets, human ratings | AC-5, 6 |
| 005 | Small run on 22,000 pairs | AC-1, 4 | Full training and comparison | AC-2, 3 |
| 006 | First gate from the small model | AC-1, 2, 4 | Retrained gate, all policies and ablations | AC-3, 5 |
| 007 | | | Whole spec | AC-1 to 4 |
| 008 | API and web page | AC-1 to 4 | Demo latency | AC-5 |

- For Review 1, Amit builds every spec (decision 2026-12-10); the listed owners keep their specs for Review 2.
- Review 1 scores are preliminary and use `val` only. `test` is kept for Review 2.
- Gate labels depend on the translation model, so they are regenerated after full training.
- A spec with work in both reviews stays in `active/` until its Review 2 criteria are met.

## Branches

| Branch | Holds |
|---|---|
| `main` | Reviewed, working code only |
| `review-1` | Prototype work, branched from `main` |
| `review-2` | Created from `main` after `review-1` is merged and tagged `review-1-demo` |

Branches follow one another so that Review 2 builds on the prototype. A fix needed for the Review 1 demo after the merge goes to `main` and is merged into `review-2`.
