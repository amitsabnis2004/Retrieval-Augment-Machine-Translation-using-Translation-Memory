# SPEC-009 Results

Tested on 2026-12-31 on Amit's laptop with Docker Desktop 29.10.2, from a fresh clone in `D:\ramt-test`, a folder with a space in its name.

| AC | State | Evidence |
|---|---|---|
| AC-1 | Met | Fresh clone, two zips, commands of `setup.md`: page works in Edge at both widths |
| AC-2 | **Open** | Needs a teammate with another computer |
| AC-3 | Met | 61 of 61 same gate decision, 61 of 61 same translation as the saved GPU results |
| AC-4 | Met | Container with `--network none`: loads and translates, with and without an example |
| AC-5 | Met | Limited to 4 cores: median 1.0 to 1.3 s for sentences up to 15 words, longest of all 3.5 s. Final setting without a core limit: median 0.7 s, longest of all 2.2 s. Memory peak 2.2 GB (limits 3 s and 5 GB) |
| AC-6 | Met | No `.env`, token, request log, model or data in either image; the zips hold only the listed files |
| AC-7 | Met | See "Native use" |

## Sizes and times

| Item | Value |
|---|---|
| `ramt-base-models.zip`, `ramt-2026-12-24-lora-r2.zip` | 3,008 MB, 111 MB |
| Images `ramt-api`, `ramt-web` | 2.29 GB, 0.38 GB |
| Setup (build, unpack, check) | 106 s on this laptop, with a fast connection and one base image already present; longer elsewhere |
| Start until the page answers | 12 s |

## Other cases checked

- Damaged zip, wrong folder, missing zip: setup names the problem and stops.
- Started without model files: `/health` says the models are not loaded and `/translate` returns 503.
- `RAMT_COMPONENTS=stub`: placeholder page works.
- `docker compose down --rmi all --volumes` removed only `ramt` images, containers and the volume. All 10 other images and 7 other volumes stayed.
- `pytorch_model.bin` is left out of the zip: its 767 tensors equal those of `model.safetensors`.
- `setup.sh`: checked for syntax and for the Docker commands it issues, not run on a real Linux or Mac.

## Native use

- **Without Docker, fresh clone, new Python environment, CPU:** the steps of `setup.md` work; 16 of 16 sentences match, median 1.1 s; the page answers.
- **Amit's normal use on the GPU:** 61 of 61 match. `RAMT_DEVICE` defaults to `cuda`, so nothing has to be set.
- 424 automated tests pass, 15 of them new (3 slow ones left out).

## Threads

With all 20 threads of this laptop a sentence took 0.9 to 1.6 s, with 4, 6 or 8 threads 0.4 to 0.8 s (four sentences each). Compose therefore sets `OMP_NUM_THREADS` to 4.

## Limits

- Not tested: another computer, Linux, Mac (also with Apple chips), a computer with 8 GB of memory.
- The picture files of the deployment diagram (`diagrams/png`, `diagrams/svg`) still show the old version; only the source is updated.
