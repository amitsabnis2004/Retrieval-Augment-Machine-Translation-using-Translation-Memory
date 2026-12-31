"""Stand-ins for the models, so the API and UI can be built without them.

Words in the input reach the UI states, in any letter case: "skip" returns only matches
below the gate threshold, "nomatch" returns none, "fail" makes retrieval raise, "toolong"
makes the translator take no example.
"""
from src.app.contracts import Components
from src.app.gate import ThresholdGate

# (English, Kannada, dense_score): two above the gate threshold and one below it.
_EXAMPLES = [
    ("Stub example: good morning.", "ಸ್ಟಬ್ ಉದಾಹರಣೆ: ಶುಭೋದಯ.", 0.91),
    ("Stub example: thank you.", "ಸ್ಟಬ್ ಉದಾಹರಣೆ: ಧನ್ಯವಾದಗಳು.", 0.80),
    ("Stub example: where is the station?", "ಸ್ಟಬ್ ಉದಾಹರಣೆ: ನಿಲ್ದಾಣ ಎಲ್ಲಿದೆ?", 0.62),
]


class StubRetriever:
    def search(self, text: str, k: int = 5, domain: str | None = None) -> list[dict]:
        words = text.lower()
        if "fail" in words:
            raise RuntimeError("Stub retrieval failure, asked for by the input")
        if not words.strip() or "nomatch" in words:
            return []
        examples = _EXAMPLES
        if "skip" in words:
            examples = [e for e in _EXAMPLES if e[2] < ThresholdGate().threshold]
        return [{"entry_id": f"stub-{rank}", "source_text": source, "target_text": target,
                 "domain": "stub", "dense_score": score, "lexical_overlap": 0.0,
                 "number_match": 1.0, "name_match": 1.0, "same_domain": False,
                 "length_ratio": 1.0, "rerank_score": score, "rank": rank}
                for rank, (source, target, score) in enumerate(examples[:k], 1)]


class StubTranslator:
    def translate(self, text: str, matches: list[dict] = []) -> str:
        if matches:
            return f"[ಸ್ಟಬ್] {len(matches)} ಉದಾಹರಣೆಗಳೊಂದಿಗೆ ಅನುವಾದ: {text}"
        return f"[ಸ್ಟಬ್] ಉದಾಹರಣೆಗಳಿಲ್ಲದ ಅನುವಾದ: {text}"

    def fitting(self, text: str, matches: list[dict]) -> list[dict]:
        return [] if "toolong" in text.lower() else matches


def stub_components() -> Components:
    return Components(StubRetriever(), ThresholdGate(), StubTranslator())
