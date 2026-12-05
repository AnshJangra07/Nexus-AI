
from pathlib import Path

from fastapi import HTTPException, status

from nexus_ai.core.config import get_settings
from nexus_ai.repositories.document_repository import DocumentRepository
from nexus_ai.services.document_processor import DocumentProcessor


class ProcessingService:

    def __init__(self):
        self.settings = get_settings()
        self.repository = DocumentRepository()
        self.processor = DocumentProcessor()

        self.extracted_dir = Path("storage/extracted")
        self.extracted_dir.mkdir(parents=True, exist_ok=True)

    def process_document(self, document_id: str) -> dict:
        document = self.repository.get(document_id)

        if document is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found.",
            )

        if document["status"] == "extracted":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document has already been processed.",
            )

        file_path = Path(document["storage_path"])

        if not file_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Original document file not found.",
            )

        try:
            self.repository.update(
                document_id,
                {"status": "processing"},
            )

            result = self.processor.extract(str(file_path))
            result = result.model_copy(
                update={"document_id": document_id}
            )

            if not result.text.strip():
                raise ValueError(
                    "No readable text was extracted from the document."
                )

            extracted_path = (
                self.extracted_dir / f"{document_id}.json"
            )

            temporary_path = extracted_path.with_suffix(".tmp")

            temporary_path.write_text(
                result.model_dump_json(indent=2),
                encoding="utf-8",
            )

            temporary_path.replace(extracted_path)

            updated_document = self.repository.update(
                document_id,
                {
                    "status": "extracted",
                    "extracted_path": str(extracted_path),
                    "extraction_method": result.extraction_method,
                    "page_count": result.page_count,
                    "ocr_pages": result.ocr_pages,
                    "character_count": len(result.text),
                },
            )

            return {
                "document_id": document_id,
                "status": updated_document["status"],
                "extraction_method": result.extraction_method,
                "page_count": result.page_count,
                "ocr_pages": result.ocr_pages,
                "character_count": len(result.text),
            }

        except Exception as exc:
            self.repository.update(
                document_id,
                {
                    "status": "failed",
                    "processing_error": str(exc),
                },
            )
            raise
