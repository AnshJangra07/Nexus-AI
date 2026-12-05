from nexus_ai.services.dependencies import (
    get_embedding_service,
    get_vector_repository,
)


class RetrievalService:

    def __init__(self):
        self.embeddings = get_embedding_service()
        self.vectors = get_vector_repository()

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[dict]:

        query_vector = self.embeddings.embed_query(query)

        return self.vectors.search(
            query_vector=query_vector,
            limit=limit,
        )