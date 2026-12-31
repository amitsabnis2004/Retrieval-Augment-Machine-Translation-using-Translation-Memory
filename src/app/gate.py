"""Fixed-threshold gate, used until the learned gate of SPEC-006 is ready."""
from src.app.contracts import GateDecision


class ThresholdGate:
    def __init__(self, threshold: float = 0.75, max_examples: int = 3):
        self.threshold = threshold
        self.max_examples = max_examples

    def decide(self, text: str, matches: list[dict]) -> GateDecision:
        selected = [m for m in matches if m["dense_score"] >= self.threshold]
        selected = selected[:self.max_examples]
        return GateDecision(bool(selected), None, selected)
