import sys
import types
import unicodedata

import nltk
import pytest

from src.evaluation import metrics

REF = ["ನಾನು ನನ್ನ ಛತ್ರಿಯನ್ನು ಬಸ್ಸಿನಲ್ಲಿ ಮರೆತೆ.", "ಅವಳ ಹೊಸ ಸೈಕಲ್‌ಗೆ ನೀಲಿ ಬುಟ್ಟಿ ಇದೆ."]


def test_identical_text_scores_100():
    assert metrics.chrfpp(REF, REF) == pytest.approx(100)
    assert metrics.bleu(REF, REF) == pytest.approx(100)
    assert metrics.sentence_chrfpp(REF[0], REF[0]) == pytest.approx(100)


def test_nfc_and_nfd_are_the_same_text():
    # U+0CC0 decomposes into two code points, so the two forms really differ
    ref = ["ನೀಲಿ ಬುಟ್ಟಿ ಇಲ್ಲಿ ಇದೆ ನೀಡಿ"]
    nfd = [unicodedata.normalize("NFD", ref[0])]
    assert nfd != ref
    assert metrics.chrfpp(nfd, ref) == pytest.approx(100)
    assert metrics.bleu(nfd, ref) == pytest.approx(100)
    assert metrics.meteor(nfd, ref) == metrics.meteor(ref, ref)
    assert metrics.sentence_chrfpp(nfd[0], ref[0]) == pytest.approx(100)


def test_empty_output_scores_zero_and_stays_in_the_corpus_score():
    assert metrics.sentence_chrfpp("", REF[0]) == 0
    for metric in (metrics.chrfpp, metrics.bleu, metrics.meteor):
        assert metric([""], REF[:1]) == 0
        assert metric([REF[0], ""], REF) < metric(REF[:1], REF[:1])


def test_meteor_is_exact_word_matching_without_any_corpus(monkeypatch):
    monkeypatch.setattr(nltk.data, "path", [])  # any corpus load would now fail
    # nltk's defaults would match these through the Porter stemmer and WordNet
    assert metrics.meteor(["running cars"], ["run car"]) == 0
    assert metrics.meteor(["automobile"], ["car"]) == 0
    assert metrics.meteor(["Car"], ["car"]) == 0  # no lowercasing either
    # 3 of 3 words in one chunk: 1 - 0.5 * (1/3)**3
    assert metrics.meteor(["a b c"], ["a b c"]) == pytest.approx(100 * (1 - 0.5 / 27))


def test_bleu_signature_names_the_settings():
    assert "tok:13a" in metrics.bleu_signature()
    assert "version:" in metrics.bleu_signature()


def test_bertscore_model_scale_and_empty_output(monkeypatch):
    seen = {}

    class FakeScorer:
        def __init__(self, model_type, device):
            seen.update(model=model_type, device=device)

        def score(self, cands, refs):
            seen["cands"] = cands
            f1 = types.SimpleNamespace(tolist=lambda: [0.5] * len(cands))
            return None, None, f1

    monkeypatch.setitem(sys.modules, "bert_score", types.SimpleNamespace(BERTScorer=FakeScorer))
    metrics._bert_scorer.cache_clear()
    try:
        assert metrics.bertscore(["ab", ""], ["ab", "cd"]) == pytest.approx(25)
    finally:
        metrics._bert_scorer.cache_clear()
    assert seen == {"model": "bert-base-multilingual-cased", "device": "cpu", "cands": ["ab"]}
