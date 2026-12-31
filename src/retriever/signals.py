"""Signals comparing a query with a candidate's English, each in 0 to 1 (SPEC-003)."""
import re

from src.data.text import normalize

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# A word (apostrophes and hyphens inside it) or the punctuation that ends a run of names.
TOKEN = re.compile(r"(?P<word>[^\W_]+(?:['’\-][^\W_]+)*)|(?P<end>[.!?])|(?P<stop>[^\w\s])")
# The period after a title does not end the sentence.
TITLES = {"mr", "mrs", "ms", "dr", "prof", "st", "shri", "smt", "sri"}

# Common sentence openers: capitalized by position, so never part of the name that follows.
OPENERS = {"the", "a", "an", "in", "on", "at", "for", "from", "of", "to", "by", "with", "and", "but",
           "this", "that", "these", "those", "his", "her", "its", "their", "our", "my", "when", "after"}


def _words(text: str) -> list[str]:
    return normalize(text).split()


def lexical_overlap(query: str, candidate: str) -> float:
    q, c = set(_words(query)), set(_words(candidate))
    return len(q & c) / len(q | c) if q and c else 0.0


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def number_match(query: str, candidate: str) -> float:
    q = _numbers(query)
    return len(q & _numbers(candidate)) / len(q) if q else 1.0


def _runs(text: str) -> tuple[list[list[tuple[str, bool]]], list[str]]:
    """Runs of capitalized words as (word, is sentence-initial), and all words that start with a letter."""
    runs, run, words = [], [], []
    initial, previous = True, ""
    for m in TOKEN.finditer(text):
        word = m["word"]
        if word is None:
            if m["end"] == "." and previous.lower() in TITLES:
                continue
            runs.append(run)
            run = []
            initial = initial or m["end"] is not None
            continue
        if word[0].isalpha():
            words.append(word)
        base = re.sub(r"['’](s|m|ve|ll|d)?$", "", word)
        if word[0].isupper() and base != "I":
            run.append((base.lower(), initial))
        else:
            runs.append(run)
            run = []
        initial, previous = False, word
    runs.append(run)
    return [r for r in runs if r], words


def names(text: str) -> set[str]:
    """Lowercased name words, found by capitalization."""
    runs, words = _runs(text)
    if len(words) >= 3 and all(w[0].isupper() for w in words):
        return set()  # headline or all capitals: capitals carry no information
    out = set()
    for run in runs:
        if run[0][1] and len(run) == 1:
            continue  # a sentence-initial capital alone
        out.update(word for word, initial in run if not (initial and word in OPENERS))
    return out


def name_match(query: str, candidate: str) -> float:
    q = names(query)
    if not q:
        return 1.0
    # Look among all candidate words, so a name that opens the candidate's sentence still counts.
    found = {re.sub(r"['’]s$", "", m["word"]).lower() for m in TOKEN.finditer(candidate) if m["word"]}
    return len(q & found) / len(q)


def length_ratio(query: str, candidate: str) -> float:
    q, c = len(_words(query)), len(_words(candidate))
    return min(q, c) / max(q, c) if q and c else 0.0
