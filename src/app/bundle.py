"""Pack and unpack the files the app needs and git does not hold (SPEC-009).

    python -m src.app.bundle pack --run <run> --out <folder>
    python -m src.app.bundle unpack --from <folder with the two zips> --to bundle

Two zips: ramt-base-models.zip (IndicTrans2 and LaBSE) and ramt-<run>.zip (translation memory,
trained model, gate). Standard library only: setup runs it in the container.
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile
from datetime import date
from pathlib import Path, PurePosixPath

BASE_ZIP = "ramt-base-models.zip"
MANIFEST = "manifest.json"
MODELS = ("models--ai4bharat--indictrans2-en-indic-dist-200M", "models--sentence-transformers--LaBSE")
SKIPPED = ("pytorch_model.bin",)  # the same weights as model.safetensors
CHUNK = 1 << 20

NOTICE = """The files in this folder come from:

- IndicTrans2 distilled 200M, AI4Bharat, MIT licence (LICENSE in its folder):
  https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M
- LaBSE, Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0):
  https://huggingface.co/sentence-transformers/LaBSE

Both are unchanged; a duplicate copy of the IndicTrans2 weights is left out.
"""

ATTRIBUTION = """The translation memory (tm_store) holds 60,000 English-Kannada pairs from BPCC by AI4Bharat:
https://huggingface.co/datasets/ai4bharat/BPCC

- Wiki and Daily parts: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- ILCI part: CC0

Changes: cleaned, filtered, Unicode NFC, a sample of the full data.
The adapter was trained on other pairs of the same sources, on top of IndicTrans2 (MIT, AI4Bharat).
"""


class BundleError(Exception):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _required(path: Path) -> Path:
    if not path.is_file():
        raise BundleError(f"{path} is missing")
    return path


def _model_files(hub: Path) -> dict[str, Path]:
    files = {}
    for model in MODELS:
        ref = _required(hub / model / "refs" / "main")
        snapshot = hub / model / "snapshots" / ref.read_text(encoding="utf-8").strip()
        _required(snapshot / "model.safetensors")
        files[f"hf-cache/hub/{model}/refs/main"] = ref
        for path in sorted(p for p in snapshot.rglob("*") if p.is_file()):
            if path.name not in SKIPPED:
                name = path.relative_to(hub / model).as_posix()
                files[f"hf-cache/hub/{model}/{name}"] = path
    return files


def _run_files(root: Path, run: str) -> dict[str, Path]:
    folder = root / "runs" / run
    names = ("config.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors",
             "gate/gate.json", "gate/gate.joblib")
    files = {f"runs/{run}/{name}": _required(folder / name) for name in names}
    for name in ("tm.db", "tm.index"):
        files[f"tm_store/{name}"] = _required(root / "data" / "tm_store" / name)
    return files


def _write_zip(path: Path, files: dict[str, Path], texts: dict[str, str], run: str | None) -> Path:
    entries = [{"path": name, "bytes": p.stat().st_size, "sha256": _sha256(p)}
               for name, p in files.items()]
    for name, text in texts.items():
        data = text.encode("utf-8")
        entries.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"run": run, "created": date.today().isoformat(), "files": entries}
    part = path.with_name(path.name + ".part")
    # Weights do not compress; storing them is much faster.
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        z.writestr(MANIFEST, json.dumps(manifest, indent=2))
        for name, text in texts.items():
            z.writestr(name, text.encode("utf-8"))
        for name, source in files.items():
            z.write(source, name)
    os.replace(part, path)
    return path


def pack(run: str, out: Path, root: Path = Path("."), hf_home: Path | None = None) -> list[Path]:
    """Writes both zips into `out`. Only the files listed here are packed."""
    hub = Path(hf_home or os.environ.get("HF_HOME") or "D:\\hf-cache") / "hub"
    run_files, model_files = _run_files(Path(root), run), _model_files(hub)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return [_write_zip(out / BASE_ZIP, model_files, {"hf-cache/NOTICE.txt": NOTICE}, None),
            _write_zip(out / f"ramt-{run}.zip", run_files, {"ATTRIBUTION.md": ATTRIBUTION}, run)]


def _safe(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts \
        and "\\" not in name and ":" not in name


def _unpack_zip(path: Path, target: Path) -> str | None:
    try:
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read(MANIFEST).decode("utf-8"))
            for entry in manifest["files"]:
                name = entry["path"]
                if not _safe(name):
                    raise BundleError(f"{path.name}: unsafe path {name!r}")
                goal = target / name
                if goal.is_file() and goal.stat().st_size == entry["bytes"] \
                        and _sha256(goal) == entry["sha256"]:
                    continue
                goal.parent.mkdir(parents=True, exist_ok=True)
                part = goal.with_name(goal.name + ".part")
                try:
                    # Checked while writing: reading 3 GB back is slow on a mounted folder.
                    digest, size = hashlib.sha256(), 0
                    with z.open(name) as source, part.open("wb") as f:
                        while chunk := source.read(CHUNK):
                            digest.update(chunk)
                            size += f.write(chunk)
                    if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
                        raise BundleError(f"{path.name}: {name} is damaged; get the zip again")
                    os.replace(part, goal)
                finally:
                    part.unlink(missing_ok=True)
                print(f"  {name}", flush=True)
            return manifest["run"]
    except (zipfile.BadZipFile, KeyError, ValueError) as error:
        raise BundleError(f"{path.name} is damaged or not a RAMT file; get it again ({error})") from error


def unpack(source: Path, target: Path) -> list[str]:
    """Unpacks and checks the zips in `source`; returns the names of the runs."""
    source, target = Path(source), Path(target)
    base = source / BASE_ZIP
    runs = sorted(p for p in source.glob("ramt-*.zip") if p.name != BASE_ZIP)
    if not base.is_file():
        raise BundleError(f"{BASE_ZIP} is not in the folder with the zip files")
    if not runs:
        raise BundleError("ramt-<run>.zip (the trained model) is not in the folder with the zip files")
    found = []
    for path in (base, *runs):
        print(f"Checking and unpacking {path.name}", flush=True)
        run = _unpack_zip(path, target)
        if run is not None:
            found.append(run)
    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.app.bundle")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pack", help="write the two zips to share")
    p.add_argument("--run", required=True)
    p.add_argument("--out", type=Path, required=True)
    u = commands.add_parser("unpack", help="unpack and check the two zips")
    u.add_argument("--from", dest="source", type=Path, required=True)
    u.add_argument("--to", dest="target", type=Path, default=Path("bundle"))
    args = parser.parse_args(argv)
    try:
        if args.command == "pack":
            for path in pack(args.run, args.out):
                print(f"{path}  {path.stat().st_size / 1e6:,.0f} MB")
        else:
            print("Ready. Trained model: " + ", ".join(unpack(args.source, args.target)))
    except (BundleError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        parser.exit(1)


if __name__ == "__main__":
    main()
