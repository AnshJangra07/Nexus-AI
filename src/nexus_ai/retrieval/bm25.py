"""In-memory BM25 over an inverted index, scored only over the caller's authorized chunks.

IDF is computed on the authorized subset so that scores cannot leak information about
documents the caller may not read. The non-negative (Lucene) IDF variant is used:
classic BM25Okapi returns zero or negative weights on small corpora.
"""

import math
from collections import Counter, defaultdict

from nexus_ai.core.text import terms

K1 = 1.5
B = 0.75


class BM25Index:
    def __init__(self, chunks: list[tuple[str, str, str]]):
        """`chunks` holds (chunk_id, version_id, text)."""
        self.version_chunks: dict[str, list[str]] = defaultdict(list)
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        for chunk_id, version_id, text in chunks:
            words = terms(text)
            self.version_chunks[version_id].append(chunk_id)
            self.lengths[chunk_id] = len(words)
            for term, count in Counter(words).items():
                self.postings[term][chunk_id] = count

    def search(self, query: str, version_ids: set[str], limit: int) -> list[tuple[str, float]]:
        allowed = {c for v in version_ids for c in self.version_chunks.get(v, ())}
        if not allowed:
            return []
        average = sum(self.lengths[c] for c in allowed) / len(allowed) or 1.0
        scores: dict[str, float] = defaultdict(float)
        for term in set(terms(query)):
            matches = [(c, n) for c, n in self.postings.get(term, {}).items() if c in allowed]
            if not matches:
                continue
            idf = math.log(1 + (len(allowed) - len(matches) + 0.5) / (len(matches) + 0.5))
            for chunk_id, count in matches:
                norm = K1 * (1 - B + B * self.lengths[chunk_id] / average)
                scores[chunk_id] += idf * count * (K1 + 1) / (count + norm)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
