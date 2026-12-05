import hashlib
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status

from nexus_ai.core.config import get_settings
from nexus_ai.repositories.document_repository import DocumentRepository
from nexus_ai.services.versioning import VersioningService

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".csv",
    ".md",
}


class DocumentService:

    def __init__(self) -> None:
        self.settings = get_settings()
        self.repository = DocumentRepository()
        self.versioning = VersioningService(self.repository)

        self.storage_dir = Path(self.settings.UPLOAD_DIR)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    async def upload_document(
        self,
        file: UploadFile,
        logical_document_id: str | None = None,
    ) -> dict:

        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Filename is required.",
            )

        extension = Path(file.filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Unsupported document format.",
            )

        if logical_document_id is not None:
            logical_document_id = logical_document_id.strip()
            if not logical_document_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Logical document ID cannot be empty.",
                )
        else:
            logical_document_id = str(uuid4())

        document_id = str(uuid4())
        destination = self.storage_dir / f"{document_id}{extension}"

        max_bytes = self.settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        total_size = 0
        sha256 = hashlib.sha256()
        first_chunk = b""

        try:
            with destination.open("wb") as output:
                while chunk := await file.read(1024 * 1024):

                    total_size += len(chunk)

                    if total_size > max_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            detail="File exceeds the maximum upload size.",
                        )

                    if not first_chunk:
                        first_chunk = chunk[:16]

                    sha256.update(chunk)
                    output.write(chunk)

            if total_size == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Empty files are not allowed.",
                )

            if extension == ".pdf" and not first_chunk.startswith(b"%PDF-"):
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail="Invalid PDF file signature.",
                )

            if extension == ".docx" and not first_chunk.startswith(b"PK"):
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail="Invalid DOCX file signature.",
                )

            document = self.versioning.register_revision(
                logical_document_id,
                {
                "document_id": document_id,
                "filename": Path(file.filename).name,
                "file_type": extension.lstrip("."),
                "file_size": total_size,
                "sha256": sha256.hexdigest(),
                "storage_path": str(destination),
                "status": "uploaded",
                "uploaded_at": datetime.now(UTC).isoformat(),
                },
            )

            return {
                "document_id": document["document_id"],
                "logical_document_id": document["logical_document_id"],
                "version": document["version"],
                "filename": document["filename"],
                "file_type": document["file_type"],
                "file_size": document["file_size"],
                "sha256": document["sha256"],
                "status": "uploaded",
                "uploaded_at": document["uploaded_at"],
            }

        except Exception:
            destination.unlink(missing_ok=True)
            raise

        finally:
            await file.close()