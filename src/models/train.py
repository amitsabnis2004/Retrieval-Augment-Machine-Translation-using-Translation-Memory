"""LoRA training with retrieved examples (SPEC-005 Task 3).

    python -m src.models.train --run <name> [--overfit | --smoke]
    python -m src.models.train --inspect        # decode three inputs and labels, train nothing

Writes `runs/<date>-<name>[-overfit|-smoke]/`: config.json, log.jsonl and, last of all, adapter/.
A run is finished only when config.json says "completed". Importing this module loads no torch.
"""
import os

# See src/data/build.py. Set before torch or faiss loads.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from contextlib import nullcontext  # noqa: E402
from datetime import date  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

from src.models.context import LOST_DIGIT, MAX_LEN, SRC_LANG, TGT_LANG, ContextBuilder  # noqa: E402
from src.models.examples import (CLOSE, PER_CONTROL, SEED, file_sha256, lower_priority, read_jsonl,  # noqa: E402
                                 training_rows)
from src.models.translation import MODEL_NAME  # noqa: E402

# Fixed by SPEC-005; nothing changes after a score has been seen.
TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LR, EPOCHS = 2e-4, 3
BATCH, MICRO = 16, 8
MIN_RETRIEVED = 2500
VAL_ROWS = 200
OVERFIT_ROWS, OVERFIT_LR, OVERFIT_EPOCHS, OVERFIT_PASS = 32, 1e-3, 150, 90.0
SMOKE_STEPS, SMOKE_LIMIT_GB = 20, 7.0


# --- batches and steps -------------------------------------------------------------------

def label_text(target: str, processor) -> str:
    """Devanagari-unified target, as the model's target side expects."""
    return processor.preprocess_batch([target], src_lang=TGT_LANG, is_target=True)[0]


def encode(sources: list[str], labels: list[str], tok) -> dict:
    x = tok(sources, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    y = tok(text_target=labels, padding=True, truncation=True, max_length=MAX_LEN,
            return_tensors="pt")
    return {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"],
            "labels": y["input_ids"].masked_fill(y["attention_mask"] == 0, -100)}


def _autocast(device: str):
    import torch

    return torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()


def _micro_batches(pairs: list[tuple[str, str]], tok, micro: int):
    """Encoded micro-batches, each with its share of all label tokens: the model averages the
    loss over tokens, so the shares give the loss of the whole batch."""
    batches = [encode([s for s, _ in pairs[i : i + micro]], [t for _, t in pairs[i : i + micro]],
                      tok) for i in range(0, len(pairs), micro)]
    counts = [int((b["labels"] != -100).sum()) for b in batches]
    return [(b, c / sum(counts)) for b, c in zip(batches, counts)]


def train_step(model, tok, optimizer, pairs, device: str, micro: int = MICRO) -> float:
    loss = 0.0
    for batch, share in _micro_batches(pairs, tok, micro):
        with _autocast(device):
            part = model(**{k: v.to(device) for k, v in batch.items()}).loss * share
        part.backward()
        loss += part.item()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss


def validation_loss(model, tok, pairs, device: str, micro: int = MICRO) -> float:
    """Mean loss per label token, dropout off."""
    import torch

    was_training = model.training
    model.eval()
    loss = 0.0
    with torch.no_grad():
        for batch, share in _micro_batches(pairs, tok, micro):
            with _autocast(device):
                loss += model(**{k: v.to(device) for k, v in batch.items()}).loss.item() * share
    model.train(was_training)
    return loss


def train_loop(model, tok, optimizer, pairs, *, epochs: int, device: str, micro: int = MICRO,
               batch: int = BATCH, max_steps: int | None = None, first: list[int] | None = None,
               on_step=None, on_epoch=None) -> None:
    """One optimizer step per `batch` rows; the last batch of an epoch may be smaller.
    `max_steps` repeats epochs until that many steps; `first` is a batch to run before them."""
    model.train()
    rng = random.Random(SEED)
    step, epoch = 0, 0
    while step < max_steps if max_steps else epoch < epochs:
        order = list(range(len(pairs)))
        rng.shuffle(order)
        batches = [order[i : i + batch] for i in range(0, len(order), batch)]
        if first and epoch == 0:
            batches.insert(0, first)
        for rows in batches:
            start = time.perf_counter()
            loss = train_step(model, tok, optimizer, [pairs[i] for i in rows], device, micro)
            step += 1
            if on_step:
                on_step({"step": step, "epoch": epoch, "loss": loss,
                         "seconds": time.perf_counter() - start})
            if step == max_steps:
                return
        if on_epoch:
            on_epoch(epoch)
        epoch += 1


def add_lora(model, dropout: float):
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA,
                                             lora_dropout=dropout, target_modules=TARGETS))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    other = [n for n in trainable if "lora_" not in n]
    if other or not trainable:
        raise RuntimeError(f"only LoRA weights may train; got {other[:3] or 'none'}")
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {count:,} of {total:,}, all LoRA")
    return model


def peak_gb(device: str) -> float:
    if not device.startswith("cuda"):
        return 0.0
    import torch

    return torch.cuda.max_memory_allocated() / 1e9


# --- run folder and record ---------------------------------------------------------------

def run_dir(runs: Path, name: str, suffix: str) -> Path:
    path = Path(runs) / f"{date.today().isoformat()}-{name}{suffix}"
    if path.exists():
        raise SystemExit(f"{path} exists already. Choose another --run name.")
    return path


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _append(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record) + "\n")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parents[2]).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for lib in ("torch", "transformers", "peft", "IndicTransToolkit", "accelerate", "sacrebleu"):
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def _hardware(device: str) -> dict:
    out = {"platform": platform.platform(), "processor": platform.processor(), "device": device}
    try:
        import psutil

        out["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    if device.startswith("cuda"):
        import torch

        out["gpu"] = torch.cuda.get_device_name()
        out["gpu_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return out


# --- data --------------------------------------------------------------------------------

def _meta(path: Path, rows: int) -> dict | None:
    """The record written beside an examples file; the file must be complete."""
    meta_path = path.with_suffix(".meta.json")
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["rows"] != rows:
        raise SystemExit(f"{path} has {rows} of {meta['rows']} rows. Finish it with: "
                         "python -m src.models.examples")
    return meta


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing {path}. Write it with: python -m src.models.examples")
    return read_jsonl(path)


def _pairs(rows: list[dict], builder: ContextBuilder, processor) -> list[tuple[str, str]]:
    """Model input, built exactly as at inference, and label text."""
    return [(builder.build(r["source_text"], r["matches"])[0],
             label_text(r["target_text"], processor)) for r in rows]


def without_lost_digits(rows: list[dict], processor) -> list[dict]:
    """Drop the rows whose label lost a digit in the toolkit's normalization."""
    return [r for r in rows if LOST_DIGIT not in label_text(r["target_text"], processor)]


def validation_rows(rows: list[dict], builder: ContextBuilder) -> list[dict]:
    """The first rows with a first match that fits and no placeholder; that match is offered."""
    out = []
    for r in rows:
        if (r["matches"] and r["matches"][0]["dense_score"] >= CLOSE
                and not builder.has_placeholder(r["source_text"])
                and builder.build(r["source_text"], r["matches"][:1])[1]):
            out.append({**r, "matches": r["matches"][:1]})
            if len(out) == VAL_ROWS:
                break
    return out


def inspect(rows: list[dict], builder: ContextBuilder, processor, tok) -> None:
    """Print three real inputs with their labels, for review before training."""
    rows = [r for r in rows if r["matches"]]
    built = [(r, *_pairs([r], builder, processor)[0]) for r in rows]
    size = [len(tok(s, truncation=True, max_length=MAX_LEN)["input_ids"]) for _, s, _ in built]
    short = min(range(len(rows)), key=size.__getitem__)
    numbers = next((i for i, r in enumerate(rows)
                    if i != short and any(c.isdigit() for c in r["source_text"])
                    and any(c.isdigit() for c in r["matches"][0]["source_text"])), None)
    longest = max(range(len(rows)), key=size.__getitem__)
    for title, i in (("short", short), ("with numbers", numbers), ("longest", longest)):
        if i is None:
            print(f"=== {title}: no such row")
            continue
        row, source, label = built[i]
        ids = tok(source, truncation=True, max_length=MAX_LEN)["input_ids"]
        lab = tok(text_target=[label])["input_ids"][0]
        print(f"=== {title} (id={row['id']}, kind={row['kind']}, "
              f"score={row['matches'][0]['dense_score']:.3f})")
        print(f"source string: {source}")
        print(f"input: {len(ids)} tokens, unknown: {ids.count(tok.unk_token_id)}")
        print(f"source pieces: {' '.join(tok.convert_ids_to_tokens(ids))}")
        print(f"label text: {label}")
        print(f"labels: {len(lab)} tokens, unknown: {lab.count(tok.unk_token_id)}")
        print(f"labels decoded: {tok.batch_decode([lab], skip_special_tokens=False)[0]}\n")


def load_model(device: str):
    """float32 weights; autocast does the bf16 (as spikes/001/train.py)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME, trust_remote_code=True, local_files_only=True, torch_dtype=torch.float32)
    return model.to(device), tok


def overfit_score(adapter: Path, rows: list[dict], device: str) -> float:
    """chrF++ of the saved adapter on its own training rows, through TranslationService."""
    from src.evaluation.metrics import chrfpp
    from src.models.translation import TranslationService

    service = TranslationService.load(adapter, device)
    hyps = service.translate_batch([r["source_text"] for r in rows], [r["matches"] for r in rows])
    return chrfpp(hyps, [r["target_text"] for r in rows])


# --- the command -------------------------------------------------------------------------

def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", help="name of the run folder")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--overfit", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--inspect", action="store_true")
    ap.add_argument("--train", type=Path, default=Path("data/processed/examples/train.jsonl"))
    ap.add_argument("--val", type=Path, default=Path("data/processed/examples/val.jsonl"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/review1.json"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if not args.run and not args.inspect:
        ap.error("--run is required")
    return args


def main(argv: list[str] | None = None, load_model=load_model, check=overfit_score) -> None:
    args = _parse(argv)
    mode = ("overfit" if args.overfit else "smoke" if args.smoke
            else "inspect" if args.inspect else "full")
    if not args.inspect:
        out = run_dir(args.runs, args.run, "" if mode == "full" else f"-{mode}")

    # Local caches only: nothing is downloaded.
    os.environ.setdefault("HF_HOME", "D:\\hf-cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    lower_priority()
    import torch
    from IndicTransToolkit import IndicProcessor

    random.seed(SEED)
    torch.manual_seed(SEED)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)

    all_rows = _read(args.train)
    train_meta = _meta(args.train, len(all_rows))
    val_all, val_meta = [], None
    if mode in ("full", "smoke"):
        val_all = _read(args.val)
        val_meta = _meta(args.val, len(val_all))
    if mode == "full":
        if not args.manifest.is_file():
            raise SystemExit(f"missing data manifest {args.manifest}")
        if train_meta is None or val_meta is None:
            raise SystemExit("the examples files have no .meta.json record; write them with: "
                             "python -m src.models.examples")
        if train_meta["tm"] != val_meta["tm"]:
            raise SystemExit("train and val examples come from different translation memories")

    model, tok = load_model("cpu" if args.inspect else args.device)
    processor = IndicProcessor(inference=False)
    builder = ContextBuilder(tok, IndicProcessor(inference=True), processor)
    rows = without_lost_digits(training_rows(all_rows, builder, SEED), processor)
    if args.inspect:
        sys.stdout.reconfigure(encoding="utf-8")
        inspect(rows, builder, processor, tok)
        return
    counts = dict(Counter(r["kind"] for r in rows))
    retrieved = counts.get("retrieved", 0)
    print(f"training rows: {counts}")
    if retrieved < MIN_RETRIEVED:
        message = (f"only {retrieved} rows have a close example that fits, under the minimum of "
                   f"{MIN_RETRIEVED} (SPEC-005 Task 2). Stop and ask Amit.")
        if mode == "full":
            raise SystemExit(message)
        print(f"warning: {message}")

    lr, epochs, dropout = LR, EPOCHS, LORA_DROPOUT
    if mode == "overfit":
        lr, epochs, dropout = OVERFIT_LR, OVERFIT_EPOCHS, 0.0
        rows = [r for r in rows if r["kind"] == "retrieved"][:OVERFIT_ROWS]
        if len(rows) < OVERFIT_ROWS:
            raise SystemExit(f"--overfit needs {OVERFIT_ROWS} retrieved rows, got {len(rows)}")
    pairs = _pairs(rows, builder, processor)
    val_pairs = _pairs(validation_rows(val_all, builder), builder, processor)
    if mode == "full" and not val_pairs:
        raise SystemExit(f"{args.val} has no row with a first match at {CLOSE} or higher")

    model = add_lora(model, dropout)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    manifest = args.manifest if args.manifest.is_file() else None
    config = {
        "status": "running", "mode": mode, "model": MODEL_NAME, "seed": SEED,
        "settings": {"lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": dropout,
                     "target_modules": TARGETS, "lr": lr, "epochs": epochs, "batch": BATCH,
                     "micro_batch": MICRO, "optimizer": "AdamW", "max_len": MAX_LEN,
                     "weights": "float32", "autocast": "bfloat16", "close": CLOSE,
                     "retrieved_per_control": PER_CONTROL,
                     "source_lang": SRC_LANG, "target_lang": TGT_LANG},
        "rows": counts, "rows_used": len(pairs), "validation_rows": len(val_pairs),
        "data": {"manifest": str(manifest) if manifest else None,
                 "manifest_sha256": file_sha256(manifest) if manifest else None,
                 "train": str(args.train), "train_sha256": file_sha256(args.train),
                 "train_record": train_meta,
                 "val": str(args.val) if val_all else None,
                 "val_sha256": file_sha256(args.val) if val_all else None},
        "code_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--", "src")),
        "versions": _versions(), "hardware": _hardware(args.device),
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "config.json", config)
    log_path = out / "log.jsonl"
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    step_seconds = []

    def on_step(record):
        step_seconds.append(record.pop("seconds"))
        record["peak_gb"] = round(peak_gb(args.device), 3)
        _append(log_path, record)
        if mode == "smoke" or record["step"] % 20 == 0:
            print(json.dumps(record), flush=True)

    def on_epoch(epoch):
        if mode != "full":
            return
        record = {"epoch": epoch, "val_loss": validation_loss(model, tok, val_pairs, args.device),
                  "peak_gb": round(peak_gb(args.device), 3)}
        _append(log_path, record)
        print(json.dumps(record), flush=True)

    start = time.time()
    first = None
    if mode == "smoke":
        # The longest rows go first, so the measured peak is the worst the data can give.
        length = [len(tok(s)["input_ids"]) + len(tok(text_target=[t])["input_ids"][0])
                  for s, t in pairs]
        first = sorted(range(len(pairs)), key=length.__getitem__, reverse=True)[:BATCH]
    train_loop(model, tok, optimizer, pairs, epochs=epochs, device=args.device,
               max_steps=SMOKE_STEPS if mode == "smoke" else None, first=first,
               on_step=on_step, on_epoch=on_epoch)

    val_seconds = 0.0
    if mode == "smoke" and val_pairs:
        t0 = time.time()
        loss = validation_loss(model, tok, val_pairs, args.device)
        val_seconds = time.time() - t0
        _append(log_path, {"val_loss": loss, "peak_gb": round(peak_gb(args.device), 3)})

    # The adapter is written last, under another name until it is whole.
    model.save_pretrained(out / "adapter.tmp")
    (out / "adapter.tmp").rename(out / "adapter")
    config["peak_gb"] = round(peak_gb(args.device), 3)
    if args.device.startswith("cuda"):
        config["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)
    config["train_seconds"] = round(time.time() - start, 1)
    failure = None

    if mode == "smoke":
        # The first two steps include warm-up and the longest batch.
        steady = step_seconds[2:]
        per_step = sum(steady) / len(steady)
        steps = EPOCHS * ((len(pairs) + BATCH - 1) // BATCH)
        minutes = (per_step * steps + EPOCHS * val_seconds) / 60
        config["smoke"] = {"peak_gb": config["peak_gb"], "seconds_per_step": round(per_step, 4),
                           "validation_seconds": round(val_seconds, 2), "full_run_steps": steps,
                           "estimated_minutes": round(minutes, 5)}
        print(f"smoke: peak GPU memory {config['peak_gb']:.2f} GB; {per_step:.3f} s per step; "
              f"estimate for {len(pairs)} rows, {EPOCHS} epochs: {steps} steps, "
              f"{minutes:.1f} min")
        if config["peak_gb"] > SMOKE_LIMIT_GB:
            failure = f"peak GPU memory {config['peak_gb']:.2f} GB is over {SMOKE_LIMIT_GB} GB"

    if mode == "overfit":
        # Free the training model before the service loads its own.
        del model, optimizer
        if args.device.startswith("cuda"):
            import gc

            gc.collect()
            torch.cuda.empty_cache()
        score = check(out / "adapter", rows, args.device)
        config["overfit_chrfpp"] = score
        print(f"overfit: chrF++ {score:.2f} on the {len(rows)} training rows")
        if score < OVERFIT_PASS:
            failure = f"overfit chrF++ {score:.2f} is under {OVERFIT_PASS:g}: the pipeline is broken"

    config["status"] = "failed" if failure else "completed"
    if failure:
        config["failure"] = failure
    _append(log_path, {"event": config["status"]})
    _write_json(out / "config.json", config)
    if failure:
        raise SystemExit(failure)
    print(f"completed: {out}")


if __name__ == "__main__":
    main()
