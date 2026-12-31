"""Shared helpers for SPEC-001. Importing this module does not load the model."""
import random

import numpy as np
from sacrebleu.metrics import CHRF

MODEL_NAME = "ai4bharat/indictrans2-en-indic-dist-200M"
SRC_LANG = "eng_Latn"
TGT_LANG = "kan_Knda"
SEED = 42


def load():
    import torch
    from IndicTransToolkit import IndicProcessor
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME, trust_remote_code=True, torch_dtype=torch.float16
        )
        .to("cuda")
        .eval()
    )
    return model, tok, IndicProcessor(inference=True)


def translate(model, tok, ip, texts, batch_size=16):
    import torch

    results = []
    for i in range(0, len(texts), batch_size):
        chunk = list(texts[i : i + batch_size])
        batch = ip.preprocess_batch(chunk, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
        x = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**x, num_beams=5, max_length=256, use_cache=True)
        dec = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        results.extend(ip.postprocess_batch(dec, lang=TGT_LANG))
    return results


_CHRF = CHRF(word_order=2)


def chrfpp(hyps, refs) -> float:
    return _CHRF.corpus_score(list(hyps), [list(refs)]).score


def bootstrap_diff(hyps_a, hyps_b, refs, n=1000, seed=42):
    hyps_a, hyps_b, refs = list(hyps_a), list(hyps_b), list(refs)
    rng = np.random.default_rng(seed)
    size = len(refs)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, size, size)
        r = [refs[i] for i in idx]
        diffs.append(chrfpp([hyps_a[i] for i in idx], r) - chrfpp([hyps_b[i] for i in idx], r))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return chrfpp(hyps_a, refs) - chrfpp(hyps_b, refs), float(low), float(high)
