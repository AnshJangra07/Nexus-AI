
from pathlib import Path

from qdrant_client import QdrantClient, models

from nexus_ai.core.config import get_settings


class VectorRepository:

    def __init__(self, vector_size: int = 384):
        settings = get_settings()

        self.collection_name = settings.QDRANT_COLLECTION

        storage_path = Path(settings.QDRANT_PATH)
        storage_path.mkdir(parents=True, exist_ok=True)

        self.client = QdrantClient(path=str(storage_path))

        self._ensure_collection(vector_size)

    def _ensure_collection(self, vector_size: int) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

        index_schemas = {
            "department": models.PayloadSchemaType.KEYWORD,
            "document_type": models.PayloadSchemaType.KEYWORD,
            "status": models.PayloadSchemaType.KEYWORD,
            "document_id": models.PayloadSchemaType.KEYWORD,
            "logical_document_id": models.PayloadSchemaType.KEYWORD,
            "version": models.PayloadSchemaType.INTEGER,
        }

        for field, field_schema in index_schemas.items():
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field,
                field_schema=field_schema,
            )

    def upsert_chunks(self, chunks: list[dict]) -> None:
        if not chunks:
            return

        points = []

        for chunk in chunks:
            points.append(
                models.PointStruct(
                    id=chunk["chunk_id"],
                    vector=chunk["vector"],
                    payload=chunk["payload"],
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def update_document_status(
        self,
        document_id: str,
        status: str,
    ) -> None:
        self.client.set_payload(
            collection_name=self.collection_name,
            payload={"status": status},
            points=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            ),
            wait=True,
        )

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        filters: dict | None = None,
    ) -> list[dict]:
        from nexus_ai.retrieval.metadata_filters import (
            build_qdrant_filter,
        )

        qdrant_filter = build_qdrant_filter(
            filters or {"status": "active"}
        )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        ).points

        return [
            {
                "score": result.score,
                **(result.payload or {}),
            }
            for result in results
        ]

    def close(self) -> None:
        self.client.close()
