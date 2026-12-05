import re
from pathlib import Path

from fastapi import HTTPException

from nexus_ai.repositories.chunk_repository import ChunkRepository
from nexus_ai.repositories.document_repository import DocumentRepository
from nexus_ai.schemas.extraction import ExtractedDocument, ExtractedPage
from nexus_ai.services.chunking_service import ChunkingService


class ChunkingPipeline:
    _page_marker = re.compile(r"(?m)^\[Page\s+(\d+)\]\s*$")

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

        extracted_document = self._load_extracted_document(
            extracted_path,
            document,
            document_id,
        )

        document_metadata = document.get("metadata") or {}
        logical_document_id = document_metadata.get(
            "logical_document_id",
            document.get("logical_document_id", document_id),
        )
        version = document_metadata.get(
            "version",
            document.get("version", 1),
        )
        chunks = []

        for page in extracted_document.pages:
            chunks.extend(
                self.chunker.create_chunks(
                    text=page.text,
                    document_id=document_id,
                    metadata={
                        **document_metadata,
                        "title": document_metadata.get(
                            "title",
                            document.get("title", document["filename"]),
                        ),
                        "department": document_metadata.get(
                            "department",
                            document.get("department"),
                        ),
                        "document_type": document_metadata.get(
                            "document_type",
                            document.get("document_type"),
                        ),
                        "access_level": document_metadata.get(
                            "access_level",
                            document.get("access_level", "internal"),
                        ),
                        "version": version,
                        "status": document_metadata.get(
                            "status",
                            document.get("document_status", "active"),
                        ),
                        "created_at": document_metadata.get(
                            "created_at",
                            document.get(
                                "created_at",
                                document.get("uploaded_at"),
                            ),
                        ),
                        "updated_at": document_metadata.get(
                            "updated_at",
                            document.get(
                                "updated_at",
                                document.get("uploaded_at"),
                            ),
                        ),
                        "source": document_metadata.get(
                            "source",
                            document.get("source", "upload"),
                        ),
                        "logical_document_id": logical_document_id,
                        "page_number": page.page_number,
                        "extraction_method": page.extraction_method,
                        "filename": document["filename"],
                        "file_type": document["file_type"],
                    },
                )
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

    def _load_extracted_document(
        self,
        extracted_path: Path,
        document: dict,
        document_id: str,
    ) -> ExtractedDocument:
        if extracted_path.suffix.lower() == ".json":
            return ExtractedDocument.model_validate_json(
                extracted_path.read_text(encoding="utf-8")
            )

        text = extracted_path.read_text(encoding="utf-8")
        markers = list(self._page_marker.finditer(text))
        extraction_method = document.get(
            "extraction_method",
            "native",
        )
        ocr_pages = set(document.get("ocr_pages", []))

        if markers:
            pages = []
            for index, marker in enumerate(markers):
                page_number = int(marker.group(1))
                content_start = marker.end()
                content_end = (
                    markers[index + 1].start()
                    if index + 1 < len(markers)
                    else len(text)
                )
                page_method = (
                    "ocr"
                    if page_number in ocr_pages
                    else (
                        "native_pdf"
                        if extraction_method in {"native_pdf", "hybrid_ocr"}
                        else extraction_method
                    )
                )
                pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text=text[content_start:content_end].strip(),
                        extraction_method=page_method,
                    )
                )
        else:
            pages = [
                ExtractedPage(
                    page_number=1,
                    text=text,
                    extraction_method=extraction_method,
                )
            ]

        return ExtractedDocument(
            document_id=document_id,
            pages=pages,
            page_count=document.get("page_count"),
            ocr_pages=list(ocr_pages),
            extraction_method=extraction_method,
        )