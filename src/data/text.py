"""Text normalization, stable IDs and pair filters (SPEC-002 section 6)."""
import re
import unicodedata
import uuid

KN_START, KN_END = 0x0C80, 0x0CFF
MIN_KN_SHARE = 0.90
MIN_RATIO, MAX_RATIO = 0.5, 3.0


def normalize(text: str) -> str:
    """NFC, lowercase, punctuation to spaces, collapsed whitespace (as spikes/001/data.py)."""
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())


def pair_id(source_text: str) -> str:
    """Stable ID from the normalized English, so rebuilds give the same IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ramt:{normalize(source_text)}"))


def _is_kannada(c: str) -> bool:
    return KN_START <= ord(c) <= KN_END


def _letters(text: str) -> list[str]:
    # Letters and combining marks: Kannada vowel signs are marks (Mc/Mn), not letters.
    return [c for c in text if unicodedata.category(c)[0] in ("L", "M")]


def clean_quotes(text: str) -> str:
    """Collapse runs of `"` (CSV escaping); if the count is then odd, drop a leading, else a trailing `"`."""
    text = re.sub(r'"{2,}', '"', text or "").strip()
    if text.count('"') % 2 == 1:
        if text.startswith('"'):
            text = text[1:]
        elif text.endswith('"'):
            text = text[:-1]
    return " ".join(text.split())


def clean_text(text: str) -> str:
    """Stored form of a sentence: NFC (one code point per composed vowel sign), quotes repaired."""
    return clean_quotes(unicodedata.normalize("NFC", text or ""))


def reject_reason(en: str, kn: str) -> str | None:
    """Why a pair is dropped: "empty", "wrong_script", "length_ratio", "quote_mismatch", or None to keep it."""
    en, kn = clean_quotes(en), clean_quotes(kn)
    if not en or not kn:
        return "empty"
    if any(_is_kannada(c) for c in en):
        return "wrong_script"
    letters = _letters(kn)
    if not letters or sum(_is_kannada(c) for c in letters) / len(letters) < MIN_KN_SHARE:
        return "wrong_script"
    if not MIN_RATIO <= len(kn) / len(en) <= MAX_RATIO:
        return "length_ratio"
    if ('"' in en) != ('"' in kn):
        return "quote_mismatch"
    return None
