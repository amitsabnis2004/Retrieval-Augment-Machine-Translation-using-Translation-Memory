# Retrieval-Augmented Low-Resource Machine Translation Using Translation Memory

English → Kannada translation that can look up verified sentence pairs in a translation memory and use them only when they are likely to help.

GITAM School of CSE, Bengaluru · Department of CSSE · Batch CSSE-08 · Guide: Mr. Gunti Spandan

## Status (2026-12-31)

Working towards **Review 1, a working prototype, about 2026-12-31**. Day-to-day progress and decisions are in [report.md](report.md).

| Part | State |
|---|---|
| Translation memory and data | Built: 60,000 pairs, 22,000 training pairs. One quality criterion failed, see [Data](#data) |
| Retrieval and reranking | Working on the real translation memory |
| Translation model (LoRA) | Trained: clearly better than the untuned model, but examples do not help it |
| Quality gate | First version trained. It skips almost every example: better than always using them, no better than never using them |
| API and web page | Working with the real model, retrieval and gate; runs on other computers with Docker ([setup.md](setup.md)) |
| Evaluation | Scoring (chrF++, BLEU, METEOR, BERTScore) and significance tests ready |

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

If no example is used, the fine-tuned model translates the sentence alone.

## Results so far

All scores are chrF++ (higher is better) with 95% intervals. They are preliminary: the test sets are kept for Review 2.

**Base model and our system, with and without the translation memory (TM)**, on the same 2,000 validation sentences ([SPEC-005](specs/active/005-context-lora/results.md)):

| System | TM example | chrF++ | BLEU | METEOR | BERTScore |
|---|---|---|---|---|---|
| Base model (untuned IndicTrans2) | Never | 55.03 | 21.83 | 36.55 | 88.46 |
| Base model | Always | 29.09 | 1.39 | 18.07 | 70.42 |
| Fine-tuned model | Never | **57.36** | **24.42** | **40.09** | **89.28** |
| Fine-tuned model | Always | 55.58 | 22.87 | 38.88 | 88.80 |
| **Our system: fine-tuned model with the gate** | Gate decides (1% of sentences) | **57.36** | **24.42** | **40.09** | **89.28** |

"Always" means whenever an example was found and fits, which is 84% of sentences. The others are translated by the same model without an example.

- **Our system against the base model:** +2.34 chrF++ (+1.96 to +2.72). All of it comes from fine-tuning.
- **The TM lowers the score of both models:** −25.94 (−26.92 to −24.97) for the base model and −1.78 (−2.15 to −1.42) for the fine-tuned one.
- **Why the base model fails with an example:** it was never trained on this input format, so it translates the example as well as, or instead of, the sentence. This shows that fine-tuning is needed to use examples in this way. It is not a fair measure of our gain: the base model without the TM is.

**Does the model use the example?** 600 held-out Samanantar sentences, each with a close example ([SPEC-001](specs/archive/001-context-injection-spike/results.md)):

| Close example compared with | Difference | 95% interval | Reading |
|---|---|---|---|
| A random example | +1.31 | +0.49 to +2.14 | The content of the example matters |
| No example, same model | +0.57 | −0.22 to +1.30 | Not clear |
| Untuned model | −0.22 | −1.15 to +0.74 | No gain shown |

So examples have an effect, but it is **not shown that they beat the untuned model**. Similarity also did not predict the gain, which is the reason for a learned gate instead of a cutoff.

**Review 1 model on 2,000 validation sentences** ([SPEC-005](specs/active/005-context-lora/results.md)). The first model often translated the example instead of the sentence, so it was retrained once on more, and more realistic, rows:

| System | First model, chrF++ | Final Review 1 model, chrF++ | BLEU | METEOR |
|---|---|---|---|---|
| Untuned model | 55.03 | 55.03 | 21.83 | 36.55 |
| **Trained, no example** | 56.60 | **57.36** | **24.42** | **40.09** |
| Trained, random example | 52.47 | 55.60 | 22.63 | 37.58 |
| Trained, retrieved example | 52.38 | 55.14 | 22.39 | 38.47 |

- **Fine-tuning helps:** +2.34 chrF++ (+1.95 to +2.72) over the untuned model.
- **Why 55.14 here and 55.58 in the other tables:** both use the same examples and the same trained model. Here, sentences without a usable example were translated by the untuned model (the rule at the time); there, by the trained model, as the system does now. Use 55.58 to compare with the gate.
- **Retrieved examples do not help so far.** For the 142 sentences with a close example (0.75 or higher), a retrieved example against a random one gives +0.99 (−0.33 to +2.34), which is not significant, and using no example does as well. With weaker examples the score drops.

**Quality gate on the same 2,000 sentences** ([SPEC-006](specs/active/006-quality-gate/results.md)):

| Policy | chrF++ | Uses an example |
|---|---|---|
| Never use the example | 57.36 | 0% |
| Always use it | 55.58 | 83.7% |
| Similarity cutoff | 57.23 | 9.9% |
| Hand-written rules | 57.36 | 5.2% |
| **Learned gate** | **57.36** | **1.05%** |
| Perfect choice (upper bound) | 58.29 | 19.1% |

- **The gate avoids harmful examples:** +1.78 (+1.42 to +2.15) over always using them.
- **It adds nothing over never using them:** 0.00 (−0.01 to +0.01). Even a perfect choice would add only 0.93, so better examples or a model that uses them better must come first.

**Limit of all these scores:** IndicTrans2 was itself trained on BPCC, so it has probably seen some of these sentences. FLORES-200 and IN22 will give the cleaner result in Review 2.

## Data

| Set | Pairs |
|---|---|
| Translation memory | 60,000 |
| Training | 22,000 |
| Gate training / development | 5,000 / 1,000 |
| Validation / test | 2,000 / 2,000 |

- **Sources:** the human-translated ILCI, Wiki and Daily parts of [BPCC](https://huggingface.co/datasets/ai4bharat/BPCC) (AI4Bharat). Wiki and Daily are licensed CC BY 4.0, ILCI CC0. Samanantar and BPCC MASSIVE were dropped because too many of their pairs were wrong in a hand check.
- **Checks passed:** no shared sentences between sets or with FLORES-200 and IN22; recall@10 of the search index is 0.990.
- **Check failed:** an AI model (Claude Opus) marked 12 of 100 translation-memory pairs (limit 5) and 5 of 100 test pairs (limit 3) as wrong. They are translation mistakes, not unrelated sentences. The data is used for Review 1 with this on record.
- **Close examples are rare:** about 18% of sentences have an example at similarity 0.65 or higher, and 7.5% at 0.75.

Details: [SPEC-002 results](specs/active/002-data-translation-memory/results.md).

## Reports

| Report | Contents |
|---|---|
| [report.md](report.md) | Progress, open decisions and log |
| [SPEC-001 results](specs/archive/001-context-injection-spike/results.md) | How the example is given to the model |
| [SPEC-002 results](specs/active/002-data-translation-memory/results.md) | Data sources, hand checks, build |
| [SPEC-003 results](specs/active/003-hybrid-retrieval-rerank/results.md) | Retrieval on the real translation memory |
| [SPEC-004 results](specs/active/004-evaluation-harness/results.md) | Scoring and comparison tools |
| [SPEC-005 results](specs/active/005-context-lora/results.md) | Translation model and training |
| [SPEC-006 results](specs/active/006-quality-gate/results.md), [literature](specs/active/006-quality-gate/literature.md) | Quality gate and related work |
| [SPEC-008 results](specs/active/008-api-web-ui/results.md) | API and web page |
| [SPEC-009 results](specs/active/009-containerised-app/results.md) | Running the app with Docker |

## Plan

| Milestone | Goal |
|---|---|
| Review 1 | Working prototype: small translation memory, small fine-tune, first version of the gate, web demo |
| Review 2 | Full fine-tuning, retrained gate measured against fixed rules, user corrections, final evaluation |

Specs, owners and the scope of each review are in [specs/README.md](specs/README.md).

**Evaluation:** chrF++ (primary), BLEU, METEOR, BERTScore and human ratings, comparing the system with the untuned baseline.

## Setup (Windows)

Needs Python 3.11. An NVIDIA GPU is needed for training. To run only the web page, use [setup.md](setup.md) instead.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Run these from the repository root. On Windows, `requirements.txt` installs a pure-Python copy of IndicTransToolkit from [third_party/](third_party/indictranstoolkit/). Do not run `pip install --upgrade -r requirements.txt`: it replaces the CUDA build of torch with the CPU build from PyPI.

The [IndicTrans2 model](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M) is downloaded from Hugging Face and may require accepting its terms and running `hf auth login`.

## Run the web page

**On any computer, with Docker:** follow **[setup.md](setup.md)**. It needs no graphics card, Python, Node.js or Hugging Face account, only Docker and two model files that you get from the lead. In short:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1 "<folder with the two zip files>"    # once; Linux and Mac: sh setup.sh <folder>
docker compose up
```

**On the lead's laptop, with the NVIDIA GPU:** the built data (`data/tm_store/`) and the trained model (`runs/2026-12-24-lora-r2/`, with `adapter/` and `gate/gate.joblib`) are already there. They are not in the repository. In a first PowerShell window, from the repository root:

```powershell
$env:RAMT_COMPONENTS = "real"; $env:RAMT_RUN = "2026-12-24-lora-r2"
.venv\Scripts\python.exe -m uvicorn src.app.main:app --port 8000
```

In a second one:

```powershell
cd frontend
npm install        # first time only
npm run build      # first time, and after a change to the page
npm start
```

Open http://localhost:3000. http://localhost:8000/health must show `"models_loaded":true`. The first translation takes about 3 seconds. Later short ones take under 1 second on the GPU and about 1 second in Docker. Stop with Ctrl + C.

| Sentence to try | What happens |
|---|---|
| lower the volume please | An example is used and changes the translation |
| Drinking warm water every morning is good for health. | A similar example is found but skipped |
| Please call 9845012345 before 12/01/2027. | Skipped; the number and date are kept |

The gate uses an example in only about 1% of sentences. To see the page without data, model or GPU, leave out the `RAMT_COMPONENTS` line: it then shows placeholder text instead of translations.

## Rebuild everything

Run from the repository root with the virtual environment active, one step at a time. The BPCC and IN22 datasets need accepted terms on Hugging Face. Times are from an RTX 5060 Laptop (8 GB).

```powershell
$env:PYTHONHASHSEED = 0
$env:HF_HOME = "D:\hf-cache"      # any folder for model downloads; set it if you have no D: drive

# 1. Data, translation memory and search index (about 16 min), then a check of the build
python -m src.data.build --scale review1 --light
python -m src.data.verify --scale review1

# 2. Find examples and train (about 22 min). The run is saved as runs/<date>-<name>
python -m src.models.examples --splits train gate_train gate_dev val
python -m src.models.train --run <name>

# 3. Translate with every system
$run = "<date>-<name>"
foreach ($system in "adapter_none", "retrieved") {
  foreach ($split in "gate_train", "gate_dev", "val") {
    python -m src.models.predict --run $run --split $split --system $system
  }
}
python -m src.models.predict --run $run --split gate_dev --system untuned
python -m src.models.predict --run $run --split val --system untuned
python -m src.models.predict --run $run --split val --system random
python -m src.models.predict --run $run --split val --system untuned_retrieved    # base model with the example

# 4. Label, train and compare the gate
python -m src.gate.labels --run $run
python -m src.gate.train --run $run
python -m src.gate.policies --run $run --split val

# 5. Scores of one system, and a comparison of two with 95% intervals
$val = "data/predictions/$run/val"
python -m src.evaluation score "$val/policy_learned.jsonl" --name <result-name> --bertscore --device cuda
python -m src.evaluation compare "$val/policy_learned.jsonl" "$val/policy_never.jsonl"
```

Tests: `python -m pytest tests spikes/001 -q -m "not slow"`

## Repository

| Path | Contents |
|---|---|
| `src/` | Data pipeline, retriever, translation model, gate, evaluation, API |
| `frontend/` | Next.js web page |
| `setup.md`, `setup.ps1`, `setup.sh`, `compose.yaml`, `docker/` | Running the app with Docker |
| `tests/` | Automated tests |
| `runs/` | Settings and loss logs of training runs (weights are not committed) |
| `specs/` | Active and archived specs, plans and results |
| `spikes/` | Code of the SPEC-001 experiment |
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
