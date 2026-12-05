from pathlib import Path

from fastapi import HTTPException

from nexus_ai.repositories.document_repository import DocumentRepository
from nexus_ai.repositories.chunk_repository import ChunkRepository
from nexus_ai.services.chunking_service import ChunkingService


class ChunkingPipeline:

    def __init__(self):
        self.documents = DocumentRepository()
        self.chunks = ChunkRepository()
        self.chunker = ChunkingService()

    def chunk_document(self, document_id: str) -> dict:

        document = self.documents.get(document_id)

        if document is None:
            raise HTTPException(404, "Document not found.")

        if document["status"] != "extracted":
            raise HTTPException(
                409,
                "Document must be extracted before chunking.",
            )

        extracted_path = Path(document["extracted_path"])

        if not extracted_path.is_file():
            raise HTTPException(404, "Extracted text not found.")

        text = extracted_path.read_text(encoding="utf-8")

        chunks = self.chunker.create_chunks(
            text=text,
            document_id=document_id,
            metadata={
                "filename": document["filename"],
                "file_type": document["file_type"],
            },
        )

        if not chunks:
            raise HTTPException(
                422,
                "No usable chunks could be created.",
            )

        self.chunks.save_chunks(document_id, chunks)

        self.documents.update(
            document_id,
            {
                "status": "chunked",
                "chunk_count": len(chunks),
            },
        )

        return {
            "document_id": document_id,
            "status": "chunked",
            "chunk_count": len(chunks),
            "total_tokens": sum(
                chunk.token_count for chunk in chunks
            ),
        }