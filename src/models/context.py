"""Build the model input from a sentence and its retrieved matches (SPEC-005).

Format, as trained in SPEC-001 option A:
    eng_Latn kan_Knda {en} ### {kn, native script} ### {query}

Importing this module does not load torch or a model.
"""
import re
from functools import lru_cache

SRC_LANG = "eng_Latn"
TGT_LANG = "kan_Knda"
LOST_DIGIT = "\\1"  # indicnlp turns a digit followed by ":" into this and loses the digit
SEP = "###"
PREFIX = f"{SRC_LANG} {TGT_LANG} "
MAX_LEN = 256
# How the model writes the toolkit's <ID1>, in the Devanagari it decodes to. The toolkit itself
# misses the most common form, "< ऐ. डि. 1 >" (SPEC-005 results.md).
_PLACEHOLDER = re.compile(
    r"[<\[]?\s*(?<!\w)(?:ID|id|I\s*\.\s*D\s*\.?|(?:ऐ|आइ|आई|अय|ई|इ)\s*\.?\s*(?:डी|डि)\s*\.?)"
    r"\s*(\d+)\s*[>\]]?")


@lru_cache(maxsize=None)
def _kn_normalizer():
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

    return IndicNormalizerFactory().get_normalizer("kn")


def restore_forms(decoded: str, placeholders: dict[str, str]) -> str:
    """Rewrite each known spelling of a placeholder as <IDn>, which the toolkit then replaces.
    Text without one of this sentence's placeholders is returned unchanged."""
    changed = False

    def fix(found: re.Match) -> str:
        nonlocal changed
        tag = f"<ID{int(found.group(1))}>"
        if tag not in placeholders:
            return found.group(0)
        changed = True
        return f" {tag} "

    fixed = _PLACEHOLDER.sub(fix, decoded)
    return " ".join(fixed.split()) if changed else decoded


class ContextBuilder:
    """`processor` is an IndicProcessor(inference=True): every build queues exactly one
    placeholder map, the query's, for postprocessing. `example_processor` is an
    IndicProcessor(inference=False): examples get no placeholders."""

    def __init__(self, tokenizer, processor, example_processor, max_len: int = MAX_LEN):
        self.tokenizer = tokenizer
        self.processor = processor
        self.example_processor = example_processor
        self.max_len = max_len

    def clear(self) -> None:
        """Drop queued placeholder maps, so none reaches another sentence."""
        self.processor._placeholder_entity_maps.queue.clear()

    def has_placeholder(self, text: str) -> bool:
        """True when the toolkit replaces a number, date, email or link in the text."""
        self.clear()
        self.processor.preprocess_batch([text], SRC_LANG, TGT_LANG)
        found = bool(self.processor._placeholder_entity_maps.queue[-1])
        self.clear()
        return found

    def build(self, text: str, matches: list[dict]) -> tuple[str, list[dict]]:
        """The model input and the matches it contains."""
        self.clear()
        return self.build_queued(text, matches)

    def build_queued(self, text: str, matches: list[dict]) -> tuple[str, list[dict]]:
        """As `build`, but keeps the maps already queued: for building a batch."""
        untuned = self.processor.preprocess_batch([text], SRC_LANG, TGT_LANG)[0]
        source, used = untuned, []
        # The separator in the sentence or in an example would be ambiguous. A sentence with a
        # placeholder gets no example: the adapter was trained without placeholders.
        if SEP in text or self.processor._placeholder_entity_maps.queue[-1]:
            return source, used
        query = untuned[len(PREFIX):]
        parts = []
        for match in matches:
            example = self._example(match)
            if example is None:
                continue
            candidate = PREFIX + f" {SEP} ".join([*parts, *example, query])
            # An example that does not fit whole is dropped, never cut.
            if len(self.tokenizer(candidate, truncation=False)["input_ids"]) > self.max_len:
                continue
            source = candidate
            parts.extend(example)
            used.append(match)
        return source, used

    def _example(self, match: dict) -> tuple[str, str] | None:
        en, kn = match.get("source_text") or "", match.get("target_text") or ""
        if not en.strip() or not kn.strip() or SEP in en or SEP in kn:
            return None
        prepared = self.example_processor.preprocess_batch([en], SRC_LANG, TGT_LANG)[0]
        en = " ".join(prepared[len(PREFIX):].split())
        kn = " ".join(self._kannada(kn).split())
        return (en, kn) if en and kn and LOST_DIGIT not in kn else None

    def _kannada(self, text: str) -> str:
        """Prepared like the toolkit's Indic path, without transliteration."""
        from indicnlp.tokenize import indic_tokenize

        ip = self.example_processor
        text = ip._punc_norm(text).translate(ip._digits_translation_table)
        normed = _kn_normalizer().normalize(text.strip())
        return " ".join(indic_tokenize.trivial_tokenize(normed, "kn"))
