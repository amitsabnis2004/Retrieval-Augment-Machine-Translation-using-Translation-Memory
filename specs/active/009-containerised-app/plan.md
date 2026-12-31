# Containerised App Implementation Plan

> **For agentic workers:** built inline by the main session; the tasks share one interface. Steps use checkbox syntax.

**Goal:** a clone plus two zip files runs the real web page on any computer with Docker, on the CPU.

**Architecture:** two images (`ramt-api`, `ramt-web`) started by Compose. Models and data are mounted read-only from `bundle/`. One standard-library Python module packs, unpacks and checks the zips; the setup scripts run it inside the API image, so the user needs only Docker.

**Tech Stack:** Docker Compose, Python 3.11 slim, torch CPU, Node 24, Next.js standalone output.

**Spec:** `specs/active/009-containerised-app/spec.md`

## Global Constraints

- Branch `review-1` only. Push only when Amit asks.
- Docker names start with `ramt`. Never `docker prune`, never touch other projects' images, containers or volumes.
- No model, gate or result changes. Native Windows use stays the same: `RAMT_DEVICE` defaults to `cuda`.
- Package versions equal the native ones where a package is used by the app; `transformers==4.49.0`, `peft<1.0`, vendored IndicTransToolkit.
- Models, data, zips and `bundle/` are never committed or copied into an image.
- Ports are bound to `127.0.0.1`.

## Review Focus

- A zip entry with `..` or an absolute path must not write outside the target (Task 1).
- A half-downloaded or altered zip: setup names the file and stops (Task 1).
- Setup run twice, or again with a newer run: works, and does not unpack what is already correct (Task 1).
- `docker compose up` before setup: page opens, translation says the models are not loaded (Task 3).
- Shell scripts checked out on Windows with CRLF must still run on Linux and Mac (Task 3).

---

### Task 1: Bundle module

**Files:** create `src/app/bundle.py`, `tests/app/test_bundle.py`.

**Produces:** (standard library only)
- `pack(run: str, out: Path, root: Path = Path("."), hf_home: Path | None = None) -> list[Path]` writes `ramt-base-models.zip` and `ramt-<run>.zip` from a fixed list of files; `pytorch_model.bin` is left out (same weights as `model.safetensors`).
- `unpack(source: Path, target: Path) -> list[str]` finds both zips, checks every file against `manifest.json` (size and SHA-256) and returns the run names. Raises `BundleError` with the file name.
- CLI: `python -m src.app.bundle pack|unpack`.

- [x] Tests: round trip; each Review Focus line of this task; nothing outside the fixed list is packed; a missing zip is named.

### Task 2: Device setting

**Files:** modify `src/app/real.py`, `tests/app/test_real.py`.

- [x] `RAMT_DEVICE`: `cuda` by default, `cpu` allowed, anything else is an error. Test each.

### Task 3: Images, Compose and setup

**Files:** create `docker/api.Dockerfile`, `docker/web.Dockerfile`, `docker/requirements.txt` (exact versions), `compose.yaml`, `.dockerignore`, `.gitattributes`, `setup.ps1`, `setup.sh`; modify `.gitignore`, `frontend/next.config.mjs`.

- [x] API image: non-root user, no models; `HF_HUB_OFFLINE=1`; the remote model code is cached outside the read-only mount.
- [x] Web image: standalone output, only when built for Docker.
- [x] Health check answers once loading has finished; the page waits for it.

### Task 4: Checks and documentation

- [x] AC-1, 3, 4, 5, 6 and 7 with real output in `results.md`.
- [ ] AC-2: a teammate follows `setup.md` on another computer.
- [x] README: "Run with Docker" first, with sizes, steps and common problems. Update `report.md`, `specs/README.md` and `deployment-diagram-diagram8.uml`.
