
from nexus_ai.services.bm25_service import BM25Service
from nexus_ai.services.dependencies import (
    get_embedding_service,
    get_reranking_service,
    get_vector_repository,
)
from nexus_ai.services.ranking_service import RankingService


class RetrievalService:

    def __init__(self):
        self.embeddings = get_embedding_service()
        self.vectors = get_vector_repository()

        self.bm25 = BM25Service()
        self.ranking = RankingService(rrf_k=60)
        self.reranker = get_reranking_service()

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: dict | None = None,
    ) -> list[dict]:
        filters = filters or {"status": "active"}

        # Retrieve candidates using dense search.
        query_vector = self.embeddings.embed_query(query)

        dense_results = self.vectors.search(
            query_vector=query_vector,
            limit=20,
            filters=filters,
        )

        # Retrieve candidates using keyword search.
        keyword_results = self.bm25.search(
            query=query,
            limit=20,
            filters=filters,
        )

        # Merge rankings using RRF.
        hybrid_results = self.ranking.reciprocal_rank_fusion(
            ranked_lists=[
                dense_results,
                keyword_results,
            ],
            limit=20,
        )

        return self.reranker.rerank(
            query=query,
            candidates=hybrid_results,
            top_k=limit,
        )
