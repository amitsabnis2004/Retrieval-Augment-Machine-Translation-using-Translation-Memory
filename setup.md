# Setup: run the project on your computer

Follow these steps to get the web page running with the real translation model. You don't need a graphics card, Python, Node.js or a Hugging Face account.

| I want to | Go to |
|---|---|
| Run the web page | [Run with Docker](#run-with-docker) (recommended) |
| Run it without Docker | [Run without Docker (Windows)](#run-without-docker-windows) |
| Fix a problem | [Common problems](#common-problems) |
| Create the files for others | [For the project owner](#for-the-project-owner-create-the-files) |
| Train the model again | [README, "Rebuild everything"](README.md#rebuild-everything) (needs an NVIDIA graphics card) |

## Run with Docker

### 1. Check your computer

- **Memory:** 8 GB, better 16 GB on Windows and Mac.
- **Free disk space:** about 12 GB.
- **Internet:** only for steps 2 to 5. After that the app works offline.

### 2. Install Docker

- **Windows or Mac:** install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and start it. Wait until it says that the engine is running.
- **Linux:** install [Docker Engine](https://docs.docker.com/engine/install/) with the Compose plugin.

Check it in a terminal (PowerShell on Windows). Both commands must print a version:

```
docker version
docker compose version
```

### 3. Get the code

```
git clone -b review-1 https://github.com/amitsabnis2004/Retrieval-Augment-Machine-Translation-using-Translation-Memory.git ramt
cd ramt
```

Without Git: open the repository on GitHub, choose the branch `review-1`, then **Code**, **Download ZIP**. Unpack it and open a terminal in that folder.

### 4. Get the two model files

They are too large for GitHub. Ask Amit for the link and put both in one folder, for example `Downloads`. **Do not unpack them.**

| File | Size | Contents |
|---|---|---|
| `ramt-base-models.zip` | 3.0 GB | IndicTrans2 and LaBSE |
| `ramt-2026-12-24-lora-r2.zip` | 111 MB | Our trained model, the quality gate and the translation memory |

### 5. Run the setup (once)

Use the folder that holds the two files.

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1 "$HOME\Downloads"
```

Linux or Mac:

```sh
sh setup.sh ~/Downloads
```

It builds the app, then unpacks and checks the files. This takes a few minutes, depending on your internet speed. It is finished when you see:

```
Setup is done. Start the app with: docker compose up
```

You can now delete the two zip files.

### 6. Start the app

```
docker compose up
```

Wait for the line with `ramt-web-1 Started` or `Ready`, usually under a minute, and open **http://localhost:3000**. Keep the terminal open.

### 7. Try it

Switch on "Also translate without examples" and translate these:

| Sentence | What you should see |
|---|---|
| lower the volume please | "Examples used": the example changes the translation |
| Drinking warm water every morning is good for health. | "Examples skipped": a similar sentence is found but not used |
| Please call 9845012345 before 12/01/2027. | "Examples skipped": the number and date stay correct |

A sentence takes about 1 second, a long one up to 3; the first one can take longer. Most sentences show "Examples skipped": the gate uses an example in only about 1% of them.

### 8. Stop it, and start it again

- **Stop:** press Ctrl + C in the terminal, or run `docker compose down`.
- **Start again:** `docker compose up` in the project folder. The setup is not needed again.

### Update to a newer version

```
git pull
```

Then repeat step 5 with the new model file and step 6. If the model has a new name, set it before starting. For example, in PowerShell: `$env:RAMT_RUN = "<name>"`, or on Linux and Mac: `export RAMT_RUN=<name>`.

### Remove everything

Run this in the project folder, then delete the folder. It removes only this project's images and its log of translated sentences, nothing from your other Docker projects.

```
docker compose down --rmi all --volumes
```

## Common problems

| Problem | What to do |
|---|---|
| `docker` is not recognized, or "cannot connect to the Docker daemon" | Start Docker Desktop, wait until it is running, open a new terminal |
| Docker Desktop asks for WSL 2 or virtualization | Follow its link; virtualization may have to be switched on in the BIOS |
| "ramt-base-models.zip is damaged" | The download was cut off. Download that file again |
| "... is not in the folder with the zip files" | Give the setup the folder that holds both files, with their original names |
| "running scripts is disabled on this system" | Use the full command from step 5, with `-ExecutionPolicy Bypass` |
| "port is already allocated" or "address already in use" | Another program uses port 3000 or 8000. Stop it, then start again |
| The page says the models are not loaded | Run step 5, then `docker compose down` and `docker compose up`. Details: `docker compose logs api` |
| The app stops while loading, or is very slow | Docker has too little memory. Close other programs, or give Docker at least 4 GB |
| "No answer from the translation API" | Open `http://localhost:3000` on the computer that runs the app; another computer's address is not allowed. If it still fails, check that `docker compose ps` shows both parts as `Up` |

To check the service itself, open http://localhost:8000/health. It must show `"models_loaded":true`.

To see only the page, without the model files: set `RAMT_COMPONENTS` to `stub` before `docker compose up --build`. It then shows placeholder text instead of translations.

## Run without Docker (Windows)

You need [Python 3.11](https://www.python.org/downloads/release/python-3119/), [Node.js](https://nodejs.org/) 20.9 or newer, and steps 3 and 4 from above. Run everything in PowerShell from the project folder.

**Install (once):**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r docker\requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps .\third_party\indictranstoolkit

# Unpack the model files and put them where the app expects them
.venv\Scripts\python.exe -m src.app.bundle unpack --from "$HOME\Downloads" --to bundle
Copy-Item bundle\tm_store data -Recurse -Force
Copy-Item bundle\runs\* runs -Recurse -Force

cd frontend
npm install
npm run build
cd ..
```

**Start the translation service** in a first window:

```powershell
$env:RAMT_COMPONENTS = "real"; $env:RAMT_RUN = "2026-12-24-lora-r2"; $env:RAMT_DEVICE = "cpu"
$env:HF_HOME = "$PWD\bundle\hf-cache"; $env:HF_HUB_OFFLINE = "1"; $env:PYTHONHASHSEED = "0"
.venv\Scripts\python.exe -m uvicorn src.app.main:app --port 8000
```

**Start the web page** in a second window, then open http://localhost:3000:

```powershell
cd frontend
npm start
```

This runs on the processor. For training and for running on an NVIDIA card, use the [README setup](README.md#setup-windows) instead.

## For the project owner: create the files

On the computer with the trained model, from the project folder:

```powershell
.venv\Scripts\python.exe -m src.app.bundle pack --run 2026-12-24-lora-r2 --out D:\ramt-share
```

Upload both files to a folder that only the intended people can open, and send them the link and this page. After a new training, only the small file changes; `ramt-base-models.zip` stays the same.

The files hold only the models, the gate and the translation memory with its licence notes. Tokens, the log of translated sentences and the training data are never included.
