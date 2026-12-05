from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str

    chunk_index: int
    text: str

    token_count: int

    page_number: int | None = None

    metadata: dict = Field(default_factory=dict)