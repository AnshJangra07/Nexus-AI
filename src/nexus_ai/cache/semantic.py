"""Semantic answer cache with strict guards against false equivalence.

Embedding similarity alone happily equates "leave policy 2025" with "leave policy 2026",
or "can I" with "can I not". A hit therefore also requires identical numbers, identical
negation polarity and compatible content terms.
"""

from nexus_ai.cache.layers import Cache
from nexus_ai.core.text import negated, numbers, terms

MAX_ENTRIES_PER_SCOPE = 100
MIN_TERM_OVERLAP = 0.6


def compatible(first: str, second: str) -> bool:
    if numbers(first) != numbers(second) or negated(first) != negated(second):
        return False
    a, b = set(terms(first)), set(terms(second))
    if not a or not b:
        return a == b
    return len(a & b) / len(a | b) >= MIN_TERM_OVERLAP


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return dot / norm if norm else 0.0


class SemanticCache:
    def __init__(self, cache: Cache, threshold: float, enabled: bool = True):
        self.cache = cache
        self.threshold = threshold
        self.enabled = enabled

    def lookup(self, scope: tuple, question: str, vector: list[float]) -> dict | None:
        if not self.enabled:
            return None
        best, best_score = None, self.threshold
        for entry in self.cache.get("semantic", *scope) or []:
            if len(entry["vector"]) != len(vector) or not compatible(question, entry["question"]):
                continue
            score = _cosine(vector, entry["vector"])
            if score >= best_score:
                best, best_score = entry["answer"], score
        return best

    def store(self, scope: tuple, question: str, vector: list[float], answer: dict) -> None:
        if not self.enabled:
            return
        entries = self.cache.get("semantic", *scope) or []
        entries = [e for e in entries if e["question"] != question]
        entries.append({"question": question, "vector": vector, "answer": answer})
        self.cache.set("semantic", entries[-MAX_ENTRIES_PER_SCOPE:], *scope)
