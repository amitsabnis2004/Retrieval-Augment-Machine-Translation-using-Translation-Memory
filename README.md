# Retrieval-Augmented Low-Resource Machine Translation Using Translation Memory

English → Kannada translation that can look up verified sentence pairs in a translation memory and use them only when they are likely to help.

GITAM School of CSE, Bengaluru · Department of CSSE · Batch CSSE-08 · Guide: Mr. Gunti Spandan

## Status

**Planning and setup are done; implementation has not started.** The specs are drafts and there is no application code yet.

## Idea

A similar sentence is not always a useful one. Instead of a fixed similarity cutoff, a **learned quality gate** predicts for each input whether the retrieved examples will improve the translation. If not, the system translates without them.

```text
English input
  → LaBSE embedding → FAISS search of the translation memory
  → rerank (similarity, word overlap, numbers, names, domain)
  → quality gate: use examples or skip
  → IndicTrans2 distilled 200M (LoRA)
  → Kannada output
```

A trained IndicTrans2 responds to the example's content: a close example beats a random one ([SPEC-001](specs/archive/001-context-injection-spike/results.md)). Whether examples improve on the untuned model is still to be tested.

## Plan

| Milestone | Goal |
|---|---|
| Review 1 | Working prototype: small translation memory, small fine-tune, first version of the gate, web demo |
| Review 2 | Full fine-tuning, retrained gate measured against fixed rules, user corrections, final evaluation |

Specs, owners and the scope of each review are in [specs/README.md](specs/README.md).

**Evaluation:** chrF++ (primary), BLEU, METEOR, BERTScore and human ratings, comparing the system with the untuned baseline.

## Setup (Windows)

Needs Python 3.11. An NVIDIA GPU is used for training.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Run these from the repository root. On Windows, `requirements.txt` installs a pure-Python copy of IndicTransToolkit from [third_party/](third_party/indictranstoolkit/). Do not run `pip install --upgrade -r requirements.txt`: it replaces the CUDA build of torch with the CPU build from PyPI.

The [IndicTrans2 model](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M) is downloaded from Hugging Face and may require accepting its terms and running `hf auth login`.

## Repository

| Path | Contents |
|---|---|
| `specs/` | Active and archived specs |
| `diagrams/` | Current design (UML source, PNG, SVG) |
| `docs/architecture_diagrams.md` | Earlier architecture notes; the diagrams take precedence |
| `third_party/` | Vendored IndicTransToolkit (MIT) |
| `AGENTS.md` | Project background, roles and literature |
| `CLAUDE.md`, `.claude/` | Instructions, skills and agents for Claude Code |

## Working on the project

1. Pick a spec in `specs/active/` and get it approved before writing code.
2. Work on `review-1`; `main` holds reviewed, working code. `review-2` starts after Review 1 is merged.
3. Do not commit corpora, indexes or model weights.

## Team

| Member | Area |
|---|---|
| Amit A Sabnis (lead) | Architecture, LoRA, quality gate, integration |
| Gautam Kumar | Translation memory and retrieval |
| Niranjan Sudhakar | Data pipeline and baseline |
| Sujit Lakshman B | Evaluation, testing and interface |
