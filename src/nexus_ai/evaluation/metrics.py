"""Retrieval and answer-quality metrics.

Retrieval metrics are standard. Answer metrics are deterministic lexical proxies (no LLM
judge), so they are cheap, reproducible and usable as CI regression gates. They are
proxies for - not replacements of - an LLM-judged evaluation.
"""

import math

from nexus_ai.agents.heuristics import cited_numbers, grounding
from nexus_ai.core.text import coverage


def recall_at_k(relevant: list[bool], total_relevant: int, k: int) -> float:
    return sum(relevant[:k]) / total_relevant if total_relevant else 0.0


def precision_at_k(relevant: list[bool], k: int) -> float:
    top = relevant[:k]
    return sum(top) / len(top) if top else 0.0


def mrr(relevant: list[bool]) -> float:
    return next((1 / (i + 1) for i, r in enumerate(relevant) if r), 0.0)


def ndcg_at_k(relevant: list[bool], total_relevant: int, k: int) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(relevant[:k]) if r)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(total_relevant, k)))
    return dcg / ideal if ideal else 0.0


def faithfulness(answer: str, evidence: dict[int, str]) -> float:
    return grounding(answer, evidence)[0] if answer else 0.0


def answer_relevancy(question: str, answer: str) -> float:
    return coverage(question, answer)


def context_precision(relevant: list[bool]) -> float:
    """Average precision over relevant positions (rewards ranking relevant context first)."""
    hits, total = 0, 0.0
    for i, r in enumerate(relevant, 1):
        if r:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def context_recall(expected_facts: list[str], contexts: list[str]) -> float:
    if not expected_facts:
        return 1.0
    joined = " ".join(contexts)
    return sum(coverage(fact, joined) >= 0.7 for fact in expected_facts) / len(expected_facts)


def citation_correctness(answer: str, citations: list[dict], evidence_ids: set[int],
                         expected_titles: set[str]) -> float:
    """Every cited index exists, and cited documents are among the expected sources."""
    refs = cited_numbers(answer)
    if not refs:
        return 0.0
    if not refs <= evidence_ids:
        return 0.0
    if not expected_titles:
        return 1.0
    cited_titles = {c["title"] for c in citations}
    return len(cited_titles & expected_titles) / max(len(cited_titles), 1)


def hallucination_rate(answer: str, evidence: dict[int, str]) -> float:
    return 1 - faithfulness(answer, evidence) if answer else 0.0
