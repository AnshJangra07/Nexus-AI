
import re

from rank_bm25 import BM25Okapi

from nexus_ai.repositories.chunk_repository import ChunkRepository
from nexus_ai.retrieval.metadata_filters import matches_metadata


class BM25Service:
    """Keyword-based retrieval across stored document chunks."""

    def __init__(self):
        self.repository = ChunkRepository()

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"\b[\w.-]+\b", text.lower())

    def search(
        self,
        query: str,
        limit: int = 20,
        filters: dict | None = None,
    ) -> list[dict]:
        filters = filters or {"status": "active"}
        chunks = [
            chunk
            for chunk in self.repository.get_all_chunks()
            if matches_metadata(chunk, filters)
        ]

        if not chunks:
            return []

        tokenized_documents = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

        valid_indices = [
            index
            for index, tokens in enumerate(tokenized_documents)
            if tokens
        ]

        if not valid_indices:
            return []

        valid_chunks = [chunks[index] for index in valid_indices]
        valid_documents = [
            tokenized_documents[index]
            for index in valid_indices
        ]

        bm25 = BM25Okapi(valid_documents)
        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices[:limit]:
            if scores[index] <= 0:
                continue

            results.append({
                **valid_chunks[index],
                "bm25_score": float(scores[index]),
            })

        return results
