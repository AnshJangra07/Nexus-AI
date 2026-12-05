from typing import Literal

from pydantic import BaseModel, Field


class SearchFilters(BaseModel):
    department: str | None = None

    document_type: str | None = None

    status: Literal["active", "archived"] = "active"

    document_id: str | None = None
    logical_document_id: str | None = None
    version: int | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)

    limit: int = Field(default=5, ge=1, le=20)

    filters: SearchFilters = Field(
        default_factory=SearchFilters
    )