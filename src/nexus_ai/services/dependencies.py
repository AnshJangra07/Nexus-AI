from functools import lru_cache

from nexus_ai.core.config import get_settings
from nexus_ai.repositories.vector_repository import VectorRepository
from nexus_ai.retrieval.reranking import RerankingService
from nexus_ai.services.embedding_service import EmbeddingService


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()


@lru_cache
def get_vector_repository() -> VectorRepository:
    embedding_service = get_embedding_service()

    return VectorRepository(
        vector_size=embedding_service.dimension
    )


@lru_cache
def get_reranking_service() -> RerankingService:
    return RerankingService()