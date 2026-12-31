"""SPEC-001 Task 5: LoRA training for option A (source concatenation)."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "D:\\hf-cache")

from common import MODEL_NAME, SEED, SRC_LANG, TGT_LANG, chrfpp
from data import write_jsonl
from option_a import build_source, translate_a

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_rows(rows, n):
    """n == 32: first 32 rows with score >= 0.8, all with examples.
    otherwise: first n rows, 10% (seed 42) lose their example. Returns (rows, with_example flags)."""
    if n == 32:
        picked = [r for r in rows if r["score"] >= 0.8][:32]
        return picked, [True] * len(picked)
    picked = rows[:n]
    no_ex = set(random.Random(SEED).sample(range(len(picked)), round(0.1 * len(picked))))
    return picked, [i not in no_ex for i in range(len(picked))]


def make_source(row, with_example, ip, ex_ip, tok):
    es, et = (row["ex_src"], row["ex_tgt"]) if with_example else ("", "")
    return build_source(row["src"], es, et, ip, tok, ex_ip=ex_ip)


def make_label_text(ref, ip):
    """Devanagari-unified target text, as the baseline's target side expects."""
    return ip.preprocess_batch([ref], src_lang=TGT_LANG, is_target=True)[0]


def encode_batch(sources, label_texts, tok, device):
    x = tok(sources, padding=True, truncation=True, max_length=256, return_tensors="pt")
    y = tok(text_target=label_texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    labels = y["input_ids"].masked_fill(y["attention_mask"] == 0, -100)
    return x["input_ids"].to(device), x["attention_mask"].to(device), labels.to(device)


def load_train_model():
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, trust_remote_code=True, torch_dtype=torch.float32)
    return model.to("cuda"), tok


def add_lora(model, dropout=0.05):
    from peft import LoraConfig, get_peft_model

    matched = [n for n, _ in model.named_modules() if n.split(".")[-1] in TARGETS]
    print(f"LoRA target modules matched: {len(matched)}")
    for side in ("encoder", "decoder"):
        names = [n for n in matched if f".{side}." in f".{n}"]
        print(f"  {side}: {len(names)}, e.g. {names[:2]}")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=dropout, target_modules=TARGETS))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    bad = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    assert not bad, f"non-LoRA trainable params: {bad[:3]}"
    print(f"trainable params: {trainable:,} / total {total:,} ({100 * trainable / total:.2f}%)")
    return model


def inspect(out_path, results_path=None):
    """Decode three training inputs (short example, numbers, truncated) and their labels."""
    from IndicTransToolkit import IndicProcessor
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    ip = IndicProcessor(inference=False)
    rows = read_jsonl(OUT / "train.jsonl")
    short = next(r for r in rows if len(r["src"].split()) <= 10 and len(r["ex_src"].split()) <= 10 and r["score"] >= 0.8)
    nums = next(r for r in rows if any(c.isdigit() for c in r["src"]) and any(c.isdigit() for c in r["ex_src"]))
    trunc, note = None, ""
    for r in rows:
        full = build_source(r["src"], r["ex_src"], r["ex_tgt"], ip, tok, max_len=10_000, ex_ip=ip)
        if len(tok(full)["input_ids"]) > 256:
            trunc, note = r, "natural row longer than 256 tokens untruncated"
            break
    if trunc is None:
        trunc = max(rows, key=lambda r: len(r["ex_src"]) + len(r["ex_tgt"]))
        trunc = dict(trunc, ex_src=" ".join([trunc["ex_src"]] * 6), ex_tgt=" ".join([trunc["ex_tgt"]] * 6))
        note = "no natural row exceeds 256 tokens; example repeated 6x to force truncation"
    lines = []
    for title, r in (("short example", short), ("with numbers", nums), ("truncated", trunc)):
        s = build_source(r["src"], r["ex_src"], r["ex_tgt"], ip, tok, ex_ip=ip)
        ids = tok(s, truncation=True, max_length=256)["input_ids"]
        lab_text = make_label_text(r["ref"], ip)
        lab = tok(text_target=[lab_text])["input_ids"][0]
        lines += [
            f"=== {title} (id={r['id']}, score={r['score']:.3f})" + (f" [{note}]" if title == "truncated" else ""),
            f"source string: {s}",
            f"input ids: {len(ids)} tokens, unk count: {ids.count(tok.unk_token_id)}",
            f"batch_decode(input ids, special tokens kept; NOTE this decodes with the TARGET vocab): {tok.batch_decode([ids], skip_special_tokens=False)[0]}",
            f"source-vocab pieces: {' '.join(tok.convert_ids_to_tokens(ids))}",
            f"label text (Devanagari-unified): {lab_text}",
            f"labels: {len(lab)} tokens, unk count: {lab.count(tok.unk_token_id)}",
            f"batch_decode(labels, special tokens kept): {tok.batch_decode([lab], skip_special_tokens=False)[0]}",
            "",
        ]
    text = "\n".join(lines)
    Path(out_path).write_text(text, encoding="utf-8")
    print(text)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--option", default="A", choices=["A"])
    ap.add_argument("--n", type=int, default=32, choices=[32, 5000])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default="out/A")
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    if a.inspect:
        return inspect(OUT / "A_inputs.txt")

    from IndicTransToolkit import IndicProcessor

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    out = Path(a.out) if Path(a.out).is_absolute() else HERE / a.out
    rows, flags = select_rows(read_jsonl(OUT / "train.jsonl"), a.n)
    print(f"rows: {len(rows)}, with example: {sum(flags)}")
    ip = IndicProcessor(inference=False)
    model, tok = load_train_model()
    model = add_lora(model, a.lora_dropout)
    print(f"lr {a.lr}, epochs {a.epochs}, lora dropout {a.lora_dropout}")
    sources = [make_source(r, f, ip, ip, tok) for r, f in zip(rows, flags)]
    from option_a import SEP

    n_none = sum(1 for s in sources if f" {SEP} " not in s)
    print(f"training rows with no example: {n_none} of {len(rows)} "
          f"(dropped by 10% rule: {len(rows) - sum(flags)}, did not fit: {n_none - (len(rows) - sum(flags))})")
    labels = [make_label_text(r["ref"], ip) for r in rows]

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    rng = random.Random(SEED)
    log, step, t0 = [], 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    done = False
    for epoch in range(a.epochs if not a.smoke else 10**6):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), 16):
            idx = order[i : i + 16]
            ids, mask, lab = encode_batch([sources[j] for j in idx], [labels[j] for j in idx], tok, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "epoch": epoch, "loss": loss.item(), "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
            log.append(rec)
            print(json.dumps(rec))
            if step == 200 and not a.smoke:
                total_steps = a.epochs * ((len(rows) + 15) // 16)
                est = (time.time() - t0) / 200 * total_steps
                print(f"TIME ESTIMATE: {total_steps} steps, {est / 60:.1f} min total")
                if est > 90 * 60:
                    print("estimate over 90 minutes, stopping")
                    sys.exit(2)
            if a.smoke and step >= 3:
                done = True
                break
        if done:
            break
    if a.smoke:
        print(f"smoke done: 3 steps, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, nothing saved")
        return
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    write_jsonl(out / "log.jsonl", log)
    print(f"saved adapter to {out}; {step} steps in {time.time() - t0:.0f}s")
    if a.n == 32:
        model.eval()
        eval_ip = IndicProcessor(inference=True)
        hyps = translate_a(model, tok, eval_ip, ip, rows, "close")
        score = chrfpp(hyps, [r["ref"] for r in rows])
        write_jsonl(out / "overfit_hyps.jsonl", [{"id": r["id"], "ref": r["ref"], "hyp": h} for r, h in zip(rows, hyps)])
        print(f"overfit check, close examples, {len(rows)} train rows: chrF++ = {score:.2f}")
        hyps_none = translate_a(model, tok, eval_ip, ip, rows, "none")
        score_none = chrfpp(hyps_none, [r["ref"] for r in rows])
        write_jsonl(out / "overfit_hyps_none.jsonl", [{"id": r["id"], "ref": r["ref"], "hyp": h} for r, h in zip(rows, hyps_none)])
        print(f"overfit check, no example, {len(rows)} train rows: chrF++ = {score_none:.2f}")


if __name__ == "__main__":
    main()
