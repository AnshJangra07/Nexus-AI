from pydantic import BaseModel


class ExtractedPage(BaseModel):
    page_number: int

    text: str

    extraction_method: str = "native"


class ExtractedDocument(BaseModel):
    document_id: str

    pages: list[ExtractedPage]