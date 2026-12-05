from pydantic import BaseModel, Field


class ExtractedPage(BaseModel):
    page_number: int

    text: str

    extraction_method: str = "native"


class ExtractedDocument(BaseModel):
    document_id: str

    pages: list[ExtractedPage]

    page_count: int | None = None

    ocr_pages: list[int] = Field(default_factory=list)

    extraction_method: str = "native"

    @property
    def text(self) -> str:
        if self.page_count is None and len(self.pages) == 1:
            return self.pages[0].text

        return "\n\n".join(
            f"[Page {page.page_number}]\n{page.text}"
            for page in self.pages
        )