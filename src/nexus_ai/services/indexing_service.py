from fastapi import HTTPException

from nexus_ai.repositories.chunk_repository import ChunkRepository
from nexus_ai.repositories.document_repository import DocumentRepository
from nexus_ai.services.dependencies import (
    get_embedding_service,
    get_vector_repository,
)


class IndexingService:

    def __init__(self):
        self.documents = DocumentRepository()
        self.chunks = ChunkRepository()
        self.embeddings = get_embedding_service()
        self.vectors = get_vector_repository()

    def index_document(self, document_id: str) -> dict:
        document = self.documents.get(document_id)

        if document is None:
            raise HTTPException(404, "Document not found.")

        if document["status"] not in {"chunked", "indexed"}:
            raise HTTPException(
                409,
                "Document must be chunked before indexing.",
            )

        stored_chunks = self.chunks.get_chunks(document_id)

        if not stored_chunks:
            raise HTTPException(422, "No chunks found.")

        texts = [chunk["text"] for chunk in stored_chunks]

        vectors = self.embeddings.embed_documents(texts)

        points = []

        for chunk, vector in zip(stored_chunks, vectors):
            metadata = {
                **(chunk.get("metadata") or {}),
                **(document.get("metadata") or {}),
            }
            points.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "vector": vector,
                    "payload": {
                        "document_id": document_id,
                        "chunk_id": chunk["chunk_id"],
                        "chunk_index": chunk["chunk_index"],
                        "text": chunk["text"],
                        "page_number": chunk.get("page_number"),
                        "department": metadata.get(
                            "department",
                            document.get("department"),
                        ),
                        "document_type": metadata.get(
                            "document_type",
                            document.get("document_type"),
                        ),
                        "status": metadata.get(
                            "status",
                            document.get("document_status", "active"),
                        ),
                        "version": metadata.get(
                            "version",
                            document.get("version", 1),
                        ),
                        "token_count": chunk["token_count"],
                        "metadata": metadata,
                    },
                }
            )

        self.vectors.upsert_chunks(points)

        self.documents.update(
            document_id,
            {
                "status": "indexed",
                "indexed_chunk_count": len(points),
                "embedding_model": self.embeddings.model_name,
            },
        )

        return {
            "document_id": document_id,
            "status": "indexed",
            "indexed_chunk_count": len(points),
            "embedding_dimension": self.embeddings.dimension,
        }
