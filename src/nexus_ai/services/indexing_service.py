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

        if document["status"] not in {"chunked", "indexed", "active"}:
            raise HTTPException(
                409,
                "Document must be chunked before indexing.",
            )

        stored_chunks = self.chunks.get_chunks(document_id)

        if not stored_chunks:
            raise HTTPException(422, "No chunks found.")

        texts = [chunk["text"] for chunk in stored_chunks]

        vectors = self.embeddings.embed_documents(texts)

        indexed_status = (
            "active" if document["status"] == "active" else "archived"
        )
        points = []

        for chunk, vector in zip(stored_chunks, vectors):
            metadata = {
                **(document.get("metadata") or {}),
                **(chunk.get("metadata") or {}),
            }
            metadata["status"] = indexed_status
            logical_document_id = (
                chunk.get("logical_document_id")
                or metadata.get("logical_document_id")
                or document.get("logical_document_id", document_id)
            )
            version = chunk.get("version")
            if version is None:
                version = metadata.get(
                    "version",
                    document.get("version", 1),
                )
            page_number = chunk.get("page_number")
            if page_number is None:
                page_number = metadata.get("page_number")
            extraction_method = chunk.get("extraction_method")
            if extraction_method is None:
                extraction_method = metadata.get("extraction_method")

            points.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "vector": vector,
                    "payload": {
                        "document_id": document_id,
                        "logical_document_id": logical_document_id,
                        "version": version,
                        "chunk_id": chunk["chunk_id"],
                        "chunk_index": chunk["chunk_index"],
                        "text": chunk["text"],
                        "page_number": page_number,
                        "extraction_method": extraction_method,
                        "department": metadata.get(
                            "department",
                            document.get("department"),
                        ),
                        "document_type": metadata.get(
                            "document_type",
                            document.get("document_type"),
                        ),
                        "status": indexed_status,
                        "token_count": chunk["token_count"],
                        "metadata": metadata,
                    },
                }
            )

        self.vectors.upsert_chunks(points)
        self.chunks.update_document_status(
            document_id,
            indexed_status,
        )

        self.documents.update(
            document_id,
            {
                "status": (
                    "active"
                    if document["status"] == "active"
                    else "indexed"
                ),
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
