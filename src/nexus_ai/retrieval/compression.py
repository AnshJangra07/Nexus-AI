"""Extractive context compression: keep the sentences that matter, within a budget."""

from nexus_ai.core.text import coverage, sentences
from nexus_ai.ingestion.chunking import count_tokens


def compress(query: str, text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    parts = sentences(text)
    ranked = sorted(range(len(parts)), key=lambda i: (-coverage(query, parts[i]), i))
    chosen: set[int] = set()
    used = 0
    for index in ranked:
        # Keep neighbours: the sentence after a match often carries the actual value.
        for candidate in (index, index + 1):
            if candidate < len(parts) and candidate not in chosen:
                cost = count_tokens(parts[candidate])
                if used + cost <= max_tokens:
                    chosen.add(candidate)
                    used += cost
    if not chosen:
        return text[: max_tokens * 4]
    return " ".join(parts[i] for i in sorted(chosen))
