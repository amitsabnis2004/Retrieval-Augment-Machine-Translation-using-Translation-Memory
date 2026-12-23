"""Stand-ins for the models, so the API and UI can be built without them."""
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
        if not text.strip():
            return []
        return [{"entry_id": f"stub-{rank}", "source_text": source, "target_text": target,
                 "domain": "stub", "dense_score": score, "lexical_overlap": 0.0,
                 "number_match": 1.0, "name_match": 1.0, "same_domain": False,
                 "length_ratio": 1.0, "rerank_score": score, "rank": rank}
                for rank, (source, target, score) in enumerate(_EXAMPLES[:k], 1)]


class StubTranslator:
    def translate(self, text: str, matches: list[dict] = []) -> str:
        if matches:
            return f"[ಸ್ಟಬ್] {len(matches)} ಉದಾಹರಣೆಗಳೊಂದಿಗೆ ಅನುವಾದ: {text}"
        return f"[ಸ್ಟಬ್] ಉದಾಹರಣೆಗಳಿಲ್ಲದ ಅನುವಾದ: {text}"


def stub_components() -> Components:
    return Components(StubRetriever(), ThresholdGate(), StubTranslator())
