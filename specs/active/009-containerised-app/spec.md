---
id: SPEC-009
title: Run the app on any computer with Docker
type: component
status: in-progress
owner: Amit A Sabnis
depends_on: [SPEC-003, SPEC-005, SPEC-006, SPEC-008]
created: 2026-12-31
---

## 1. Problem
The app with the real model runs only on Amit's laptop. A clone of the repository lacks the translation memory, the trained model and the gate. The code also assumes an NVIDIA GPU and a Hugging Face cache at `D:\hf-cache`, and `requirements.txt` does not fix most versions. Teammates, the guide and the panel cannot run it.

## 2. Goal and non-goals
**Goal:** on a computer with Docker, a clone of the repository plus two downloaded files runs the full web page, without Python, Node.js, a GPU, a Hugging Face account or, once the images are built, internet access.

**Non-goals:**
- Training, the data build and the evaluation in Docker. They stay native (README, "Rebuild everything") and need an NVIDIA GPU.
- GPU support in the containers. The app is fast enough on a CPU (section 3).
- Hosting on a server, access from other devices on the network, accounts.
- Any change to the model, the gate or the results.

## 3. Background
SPEC-008 has the API and page. Measured on Amit's laptop on 2026-12-31, natively on Windows:

| Fact | Value |
|---|---|
| Whole system on the CPU (retrieval, gate, translation), 4 threads | median 1.0 s, longest 1.9 s, 26 `val` sentences |
| Same translation and gate decision as the saved GPU results | 26 of 26 |
| Memory | 2.5 GB peak |
| Files only this laptop has: `data/tm_store`, adapter, gate | about 110 MB |
| Base models: IndicTrans2 200M (MIT) and LaBSE (Apache 2.0) | 1.1 GB and 1.9 GB |

IndicTrans2 on Hugging Face needs an account and accepted terms. Its MIT licence allows passing it on with the licence text.

## 4. Approach

**Containers.** Two images, started together with Docker Compose:
- `api`: Python 3.11 slim, CPU build of torch, exact versions from a lock file, and the vendored IndicTransToolkit (the same code as on Windows).
- `web`: Node.js, the built Next.js page.

**Models and data stay out of the images** and out of git. They are mounted read-only from a `bundle/` folder. An image with models inside would be over 3 GB larger and would need rebuilding after each training.

**How the files reach another computer:**

| Option | For | Against |
|---|---|---|
| **A. Two zip files (chosen):** base models (about 3 GB) and Review 1 model with TM (about 110 MB) | No account; works offline; a retraining only replaces the small file | A 3 GB file must be shared once |
| B. Small zip, base models downloaded from Hugging Face | Little to share | Each user needs an account, accepted terms and a token |
| C. Everything in one image on Docker Hub | One command | Publishes the model; over 4 GB again after each retraining |

**One command to start:** `docker compose up`. A setup script first checks and unpacks the two files.

## 5. Interfaces
| Direction | Name | Format | Produced / consumed by |
|---|---|---|---|
| Out | `ramt-base-models.zip` | `hf-cache/hub/models--*/{refs,snapshots}` of both models, with their licences; `manifest.json` | Packing script / setup |
| Out | `ramt-<run>.zip` | `tm_store/{tm.db,tm.index}`, `runs/<run>/{config.json,adapter/,gate/}`, `ATTRIBUTION.md` (BPCC sources and licences), `manifest.json` | Packing script / setup |
| Out | `manifest.json` | `run` or null, `created`, `files: [{path, bytes, sha256}]` | Setup |
| In | `python -m src.app.bundle pack --run <run> --out <folder>` | Run natively by Amit | |
| In | `setup.ps1`, `setup.sh` | Argument: folder holding the two zips. Unpacks into `bundle/` and checks it; needs only Docker | User |
| In | `RAMT_DEVICE` | `cuda` (default, as now) or `cpu`; Compose sets `cpu` | API |
| Out | `compose.yaml` | Page on `127.0.0.1:3000`, API on `127.0.0.1:8000` | User |

SPEC-008's API does not change. The request log goes to a Docker volume.

## 6. Behaviour and edge cases
- **Bundle missing or damaged:** setup names the file and stops. If Compose is started anyway, `/health` reports `models_loaded: false` and `/translate` returns 503, as in SPEC-008.
- **No bundle at hand:** `RAMT_COMPONENTS=stub` starts the page with placeholder text, as now.
- **Order:** the page starts after the API is healthy.
- **Port 3000 or 8000 in use:** Docker's error appears; the README names the fix.
- **Never packed:** `.env`, tokens, `data/app/requests.db` (sentences typed by users), training data, check sheets. The packing script uses a fixed list of what goes in.
- **Native use on Windows** works as before.

## 8. Acceptance criteria
| ID | Criterion | How to check |
|---|---|---|
| AC-1 | From a fresh clone in an empty folder plus the two zips, following only the README, the page translates with the real model | Run on Amit's laptop, commands recorded |
| AC-2 | The same on a second computer without this project installed | A teammate follows the README; device, result and problems recorded |
| AC-3 | In the container, 61 `val` sentences (21 with an example, 40 without) give the saved gate decision in 61 of 61, and the same translation in at least 60 of 61; each difference is listed | Script against the saved files |
| AC-4 | With networking to the internet blocked, the started containers still translate | Test on an internal Docker network |
| AC-5 | Median time per short sentence at most 3 s with 4 CPUs, and memory at most 5 GB | Benchmark in the container |
| AC-6 | Neither image nor zip holds `.env`, a token, the request log or training data | Listing and search of both |
| AC-7 | Native Windows use is unchanged | All existing tests pass; demo sentences give the same output |

## 9. Constraints, risks, open questions
- **Needs on the other computer:** Docker, 8 GB RAM (16 GB is safer on Windows), about 10 GB free disk. To be confirmed by AC-1 and AC-5.
- **Windows:** Docker Desktop itself runs on WSL 2. This does not move our training or development to WSL.
- **Mac with Apple chips and other CPUs:** packages should exist, but this is untested, and a translation may differ slightly.
- **Disk:** Docker Desktop on this laptop already stores its data on D: (`D:\Coding\Docker\DockerDesktopWSL`), as our rule asks. The images should add about 3 to 4 GB there. Amit's other projects use the same Docker: only this project's images, containers and volumes, all named `ramt-*`, may be removed; never a general `docker prune`.
- **Unverified:** offline loading of IndicTrans2's custom code from an unpacked cache; SQLite on a read-only mount; load time from a mounted Windows folder. Checked first in the plan.
- **Sharing:** the small zip contains 60,000 BPCC pairs (CC BY 4.0 and CC0, attribution included). Where the zips are stored, and who can open them, is decided by Amit.
- After approval, `deployment-diagram-diagram8.uml` is updated to show the two containers.

## Change log
| Date | Change | Approved by |
|---|---|---|
| 2026-12-31 | Approved. Built on the branch `review-1` only | Amit A Sabnis |
