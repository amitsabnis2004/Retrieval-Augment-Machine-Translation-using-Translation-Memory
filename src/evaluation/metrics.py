"""Metrics on a 0 to 100 scale. NFC normalization is the only preprocessing added."""
import unicodedata
from functools import lru_cache

from nltk.translate.meteor_score import single_meteor_score
from sacrebleu.metrics import BLEU, CHRF

BERTSCORE_MODEL = "bert-base-multilingual-cased"
METEOR_NOTE = (
    "exact word matching on whitespace tokens (no Kannada stemmer or synonyms); "
    "mean of sentence scores"
)

_CHRF = CHRF(word_order=2)
_BLEU = BLEU()


class _IdentityStemmer:
    def stem(self, word: str) -> str:
        return word


class _NoSynonyms:
    def synsets(self, word: str) -> list:
        return []


def nfc(texts) -> list[str]:
    return [unicodedata.normalize("NFC", t) for t in texts]


def chrfpp(outputs: list[str], references: list[str]) -> float:
    return _CHRF.corpus_score(nfc(outputs), [nfc(references)]).score


def sentence_chrfpp(output: str, reference: str) -> float:
    return chrfpp([output], [reference])


def bleu(outputs: list[str], references: list[str]) -> float:
    return _BLEU.corpus_score(nfc(outputs), [nfc(references)]).score


def bleu_signature() -> str:
    metric = BLEU()
    metric.corpus_score(["a"], [["a"]])  # the signature needs the reference count
    return str(metric.get_signature())


def meteor(outputs: list[str], references: list[str]) -> float:
    scores = [
        single_meteor_score(
            reference.split(),
            output.split(),
            preprocess=str,  # the default lowercases
            stemmer=_IdentityStemmer(),
            wordnet=_NoSynonyms(),
        )
        for output, reference in zip(nfc(outputs), nfc(references), strict=True)
    ]
    return 100 * sum(scores) / len(scores)


@lru_cache(maxsize=1)
def _bert_scorer(device: str):
    from bert_score import BERTScorer

    return BERTScorer(model_type=BERTSCORE_MODEL, device=device)


def bertscore(outputs: list[str], references: list[str], device: str = "cpu") -> float:
    """Mean sentence F1. An empty output scores zero and is not sent to the model."""
    pairs = [(o, r) for o, r in zip(nfc(outputs), nfc(references), strict=True) if o.strip()]
    if not pairs:
        return 0.0
    cands, refs = map(list, zip(*pairs))
    _, _, f1 = _bert_scorer(device).score(cands, refs)
    return 100 * sum(f1.tolist()) / len(outputs)
