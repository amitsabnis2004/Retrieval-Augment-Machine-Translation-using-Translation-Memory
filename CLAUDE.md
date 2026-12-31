# RAMT: Retrieval-Augmented Machine Translation (English → Kannada)

GITAM capstone, batch CSSE-08. Retrieves translation-memory examples (LaBSE + FAISS) and gives them to IndicTrans2 distilled 200M with LoRA. **Novelty:** a learned quality gate decides per sentence whether the examples are used, else baseline translation.

Read `AGENTS.md` only for team roles, institution details or literature. Parts of its sections 4, 6, 7 and 8 are outdated.

## Where things are

- Progress, open decisions and log: `report.md`. **Update it after any progress** (task done, result, decision, blocker), newest log entry first.
- Specs, status, owners, review plan: `specs/README.md`
- Current design: `diagrams/code/` (system design: `system-design-diagram1-v3.uml`). It wins over `AGENTS.md` and `docs/architecture_diagrams.md`.
- Process skills: `.claude/skills/ramt-spec`, `ramt-implement`, `ramt-data`, `ramt-train`, `ramt-evaluate`. Use these, not the Django/React spec skills.
- `docs/review1`, `docs/review2`: last semester's planning. This semester's Review 1 is the prototype, Review 2 the final system.

## Rules

- No product code before the user marks the spec `approved`.
- Commit or push only when the user asks. Branches: `main`, then `review-1`, then `review-2`.
- Python 3.11: `.venv\Scripts\python.exe` (Windows, PowerShell).
- Smart App Control no longer blocks packages (2026-12-21), so the Windows version pins are gone. Still keep `transformers==4.49.0`, `peft<1.0` and `third_party/indictranstoolkit`. Never run `pip install --upgrade -r requirements.txt`: it replaces the CUDA torch with a CPU build.
- Caches live on D: (`HF_HOME`, `PIP_CACHE_DIR`, `TORCH_HOME`, `NLTK_DATA`, npm cache). Keep downloads off C:.
- GPU: RTX 5060 Laptop, 8 GB; 16 GB RAM. One GPU job at a time.
- `seed=42`; `pathlib.Path`; `encoding="utf-8"` on file reads and writes; benchmark results as JSON or CSV.
- Never commit corpora, indexes or weights. No overlap between TM, training and test data.
- Primary metric chrF++; also BLEU, METEOR, BERTScore and human ratings.

## Delegation

The main session plans, delegates and checks results. The team has asked for this, so these agents need no further permission:

| Agent | Give it |
|---|---|
| `ramt-runner` (Haiku) | Mechanical tasks: run, search, report |
| `ramt-worker` (Sonnet) | One implementation task from an approved plan |
| `ramt-solver` (Opus) | Anything returned as `ESCALATE:`, or a known hard problem |

- Do small tasks directly.
- Name the spec path, the exact files to read, the task and how to check it.
- Ask for short reports; long logs go to files.
- Run in parallel only on different files.
- Spec approval and commits stay with the user.
