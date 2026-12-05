from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


DocumentStatus = Literal["active", "archived", "processing", "failed"]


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
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )