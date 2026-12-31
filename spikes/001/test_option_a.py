import os
import re

import pytest

os.environ.setdefault("HF_HOME", "D:\\hf-cache")

from option_a import SEP, build_source, derange, pair_examples, prep_example_kn  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    from common import MODEL_NAME

    return AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)


@pytest.fixture()
def ips():
    from IndicTransToolkit import IndicProcessor

    return IndicProcessor(inference=True), IndicProcessor(inference=False)


KN = "ರೈತರು ಬೆಳೆ ಬೆಳೆಯುತ್ತಾರೆ ಮತ್ತು ಮಾರುಕಟ್ಟೆಗೆ ಕಳುಹಿಸುತ್ತಾರೆ"


def test_example_that_does_not_fit_whole_gives_baseline(tok, ips):
    # Decision 2026-12-10: a half-cut Kannada example no longer matches its English,
    # so an example that does not fit whole is dropped.
    ip, ex_ip = ips
    ex_src = " ".join(["farmers grow crops and sell them"] * 70)
    ex_tgt = " ".join([KN] * 60)
    src = "The farmers met the minister yesterday."
    base = ip.preprocess_batch([src], "eng_Latn", "kan_Knda")[0]
    assert build_source(src, ex_src, ex_tgt, ip, tok, ex_ip=ex_ip) == base


def test_example_that_fits_is_kept_whole(tok, ips):
    ip, ex_ip = ips
    src = "The farmers met the minister yesterday."
    out = build_source(src, "Farmers grow crops.", KN, ip, tok, ex_ip=ex_ip)
    query = ip.preprocess_batch([src], "eng_Latn", "kan_Knda")[0].split(" ", 2)[2]
    assert len(tok(out, truncation=False)["input_ids"]) <= 256
    assert out.endswith(f" {SEP} {query}")
    assert KN.split()[-1] in out.split(f" {SEP} ")[1]


def test_empty_example_is_baseline(tok, ips):
    ip, ex_ip = ips
    src = "The farmers met the minister yesterday."
    base = ip.preprocess_batch([src], "eng_Latn", "kan_Knda")[0]
    assert build_source(src, "", "", ip, tok, ex_ip=ex_ip) == base
    assert build_source(src, "something", "", ip, tok, ex_ip=ex_ip) == base


def test_placeholders_only_from_query(tok, ips):
    ip, ex_ip = ips
    before = ip._placeholder_entity_maps.qsize()
    out = build_source("He paid 25000 rupees on 12/03/2024.", "He paid 50000 rupees.",
                       "ಅವನು 50000 ರೂಪಾಯಿ ಪಾವತಿಸಿದ.", ip, tok, ex_ip=ex_ip)
    assert ip._placeholder_entity_maps.qsize() == before + 1
    assert ex_ip._placeholder_entity_maps.qsize() == 0
    parts = out.split(f" {SEP} ")
    assert len(parts) == 3
    assert "50000" in parts[0] and "50000" in parts[1]
    assert "<ID" not in parts[0] and "<ID" not in parts[1]
    # Moses tokenization turns <ID1> into "< ID1 >"; the processor map handles both forms.
    assert re.search(r"<\s?ID1\s?>", parts[2])


def test_prep_example_kn_native():
    out = prep_example_kn("ರೈತರು ಬೆಳೆ, ಮಾರುಕಟ್ಟೆ.")
    assert not re.search(r"[\u0900-\u097F]", out)
    assert "ರೈತರು ಬೆಳೆ" in out
    assert "ರೈ ತ" not in out and not re.search(r"\s[\u0cbe-\u0ccd]", out)


def test_random_pairing_never_own():
    rows = [{"ex_src": f"s{i}", "ex_tgt": f"t{i}"} for i in range(20)]
    for seed in (1, 42, 7):
        perm = derange(len(rows), seed)
        assert sorted(perm) == list(range(20)) and all(p != i for i, p in enumerate(perm))
    pairs = pair_examples(rows, "random")
    assert all(p != (r["ex_src"], r["ex_tgt"]) for p, r in zip(pairs, rows))
    assert pair_examples(rows, "random") == pairs
    assert pair_examples(rows, "none")[0] == ("", "")


def test_count_not_fitting(tok, ips):
    from eval_a import count_not_fitting

    ip, ex_ip = ips
    big_en, big_kn = " ".join(["farmers grow crops and sell them"] * 70), " ".join([KN] * 60)
    rows = [
        {"src": "The farmers met the minister.", "ex_src": "Farmers grow crops.", "ex_tgt": KN},
        {"src": "The farmers met the minister.", "ex_src": big_en, "ex_tgt": big_kn},
        {"src": "The farmers met the minister.", "ex_src": "", "ex_tgt": ""},
    ]
    assert count_not_fitting(rows, "close", ip, ex_ip, tok) == 1
