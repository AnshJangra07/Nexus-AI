"""Rerankers. Scores order candidates; they are not probabilities."""

import itertools
from typing import Protocol

from nexus_ai.core.config import Settings
from nexus_ai.core.text import coverage, terms


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float] | None: ...


class NoReranker:
    name = "none"

    def score(self, query: str, passages: list[str]) -> None:
        return None


class LexicalReranker:
    """Term coverage plus phrase proximity. Cheap and deterministic."""

    name = "lexical"

    def score(self, query: str, passages: list[str]) -> list[float]:
        words = terms(query)
        bigrams = set(itertools.pairwise(words))
        results = []
        for passage in passages:
            tokens = terms(passage)
            found = bigrams & set(itertools.pairwise(tokens))
            phrase = len(found) / len(bigrams) if bigrams else 0.0
            results.append(0.8 * coverage(query, passage) + 0.2 * phrase)
        return results


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(self, model_name: str, device: str = "cpu"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Install the ML extra: uv sync --extra ml") from exc
        self.model = CrossEncoder(model_name, device=device)

    def score(self, query: str, passages: list[str]) -> list[float]:
        scores = self.model.predict(
            [(query, p) for p in passages], batch_size=8, show_progress_bar=False
        )
        return [float(s) for s in scores]


def build_reranker(settings: Settings) -> Reranker:
    if settings.RERANKER_PROVIDER == "cross-encoder":
        return CrossEncoderReranker(settings.RERANKER_MODEL)
    if settings.RERANKER_PROVIDER == "none":
        return NoReranker()
    return LexicalReranker()
