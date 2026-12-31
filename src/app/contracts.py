"""What the API needs from the retriever, gate and translator (SPEC-003, 005, 006)."""
from dataclasses import dataclass
from typing import Protocol


@dataclass
class GateDecision:
    use_context: bool
    probability: float | None
    selected: list[dict]


class Retriever(Protocol):
    def search(self, text: str, k: int = 5, domain: str | None = None) -> list[dict]: ...


class Gate(Protocol):
    def decide(self, text: str, matches: list[dict]) -> GateDecision: ...


class Translator(Protocol):
    def translate(self, text: str, matches: list[dict] = []) -> str:
        """An empty list of matches means translation without an example."""
        ...

    def fitting(self, text: str, matches: list[dict]) -> list[dict]:
        """The matches `translate` would really use."""
        ...


@dataclass
class Components:
    retriever: Retriever
    gate: Gate
    translator: Translator
