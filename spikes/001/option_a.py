"""SPEC-001 Task 5: option A, retrieved example concatenated to the source."""
import random
from functools import lru_cache

from common import SRC_LANG, TGT_LANG

SEP = "###"
PREFIX = f"{SRC_LANG} {TGT_LANG} "


@lru_cache(maxsize=None)
def _kn_normalizer():
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

    return IndicNormalizerFactory().get_normalizer("kn")


def prep_example_kn(text: str, ip=None) -> str:
    """Native-script Kannada, prepared like the Indic path but without transliteration
    and without placeholders."""
    from indicnlp.tokenize import indic_tokenize

    if ip is None:
        from IndicTransToolkit import IndicProcessor

        ip = IndicProcessor(inference=False)
    text = ip._punc_norm(text)
    text = text.translate(ip._digits_translation_table)
    normed = _kn_normalizer().normalize(text.strip())
    return " ".join(indic_tokenize.trivial_tokenize(normed, "kn")).strip()


def _compose(ex_en, ex_kn, query):
    return f"{PREFIX}{ex_en} {SEP} {ex_kn} {SEP} {query}"


def build_source(src, ex_src, ex_tgt, ip, tok, max_len=256, ex_ip=None):
    # Exactly one placeholder map is pushed (inference=True) or none (inference=False).
    baseline = ip.preprocess_batch([src], SRC_LANG, TGT_LANG)[0]
    if not (ex_src or "").strip() or not (ex_tgt or "").strip():
        return baseline
    if ex_ip is None:
        from IndicTransToolkit import IndicProcessor

        ex_ip = IndicProcessor(inference=False)
    query = baseline[len(PREFIX):]
    en_words = ex_ip.preprocess_batch([ex_src], SRC_LANG, TGT_LANG)[0][len(PREFIX):].split()
    kn_words = prep_example_kn(ex_tgt, ex_ip).split()

    s = _compose(" ".join(en_words), " ".join(kn_words), query)
    # An example that does not fit whole is dropped, never cut (decision 2026-12-10):
    # a half-cut Kannada side no longer matches its English.
    if not en_words or not kn_words or len(tok(s, truncation=False)["input_ids"]) > max_len:
        return baseline
    return s


def derange(n, seed=42):
    """Permutation of range(n) with no fixed point (n >= 2)."""
    if n < 2:
        raise ValueError("need at least 2 rows to shuffle examples")
    rng = random.Random(seed)
    perm = list(range(n))
    while True:
        rng.shuffle(perm)
        if all(p != i for i, p in enumerate(perm)):
            return perm


def pair_examples(rows, mode, seed=42):
    """(ex_src, ex_tgt) per row for mode close / random / none."""
    if mode == "close":
        return [(r["ex_src"], r["ex_tgt"]) for r in rows]
    if mode == "none":
        return [("", "") for _ in rows]
    if mode == "random":
        perm = derange(len(rows), seed)
        return [(rows[p]["ex_src"], rows[p]["ex_tgt"]) for p in perm]
    raise ValueError(mode)


def translate_a(model, tok, ip, ex_ip, rows, mode, batch_size=16, seed=42):
    import torch

    pairs = pair_examples(rows, mode, seed)
    results = []
    for i in range(0, len(rows), batch_size):
        batch = [
            build_source(r["src"], es, et, ip, tok, ex_ip=ex_ip)
            for r, (es, et) in zip(rows[i : i + batch_size], pairs[i : i + batch_size])
        ]
        x = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            out = model.generate(**x, num_beams=5, max_length=256, use_cache=True)
        dec = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        results.extend(ip.postprocess_batch(dec, lang=TGT_LANG))
    return results
