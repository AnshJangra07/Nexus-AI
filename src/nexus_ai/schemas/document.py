from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DocumentStatus = Literal["active", "archived", "processing", "failed"]


class DocumentUploadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    logical_document_id: str
    version: int
    filename: str
    file_type: str
    file_size: int
    sha256: str
    status: str
    uploaded_at: datetime


class DocumentMetadata(BaseModel):
    document_id: str

    logical_document_id: str

    title: str

    department: str | None = None

    document_type: str | None = None

    version: int = Field(default=1, ge=1)

    status: DocumentStatus = "active"

    source: str = "upload"

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )