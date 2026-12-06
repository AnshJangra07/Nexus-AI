import csv
import io
import zipfile
from html.parser import HTMLParser
from pathlib import Path

import pymupdf
import pytesseract
from docx import Document as WordDocument
from PIL import Image
from pydantic import BaseModel, Field

from nexus_ai.core.config import Settings

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".md", ".html", ".htm"}
MAX_DOCX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024


class ExtractionError(ValueError):
    """The file can never be processed; retrying will not help."""


class ExtractedPage(BaseModel):
    page_number: int
    text: str
    extraction_method: str = "native"


class ExtractedDocument(BaseModel):
    pages: list[ExtractedPage]
    page_count: int | None = None
    ocr_pages: list[int] = Field(default_factory=list)
    extraction_method: str = "native"

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


class _VisibleText(HTMLParser):
    """Collects visible text; script, style and hidden elements are dropped."""

    BLOCKS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "table", "section"}
    VOID = {"br", "img", "input", "meta", "link", "hr", "source", "area", "base", "col", "wbr"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.stack: list[tuple[str, bool]] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCKS:
            self.parts.append("\n")
        if tag in self.VOID:
            return
        attributes = dict(attrs)
        style = (attributes.get("style") or "").replace(" ", "").lower()
        hidden = (
            tag in {"script", "style", "noscript", "template"}
            or "hidden" in attributes
            or "display:none" in style
            or "visibility:hidden" in style
        )
        self.stack.append((tag, hidden))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break
        if tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_data(self, data):
        if not any(hidden for _, hidden in self.stack):
            self.parts.append(data)


class DocumentProcessor:
    """Extract readable text from supported enterprise documents."""

    def __init__(self, settings: Settings):
        self.settings = settings
        if settings.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

    def extract(self, file_path: str) -> ExtractedDocument:
        path = Path(file_path)
        extension = path.suffix.lower()

        if extension in {".html", ".htm"}:
            return self._extract_html(path)

        if extension == ".pdf":
            return self._extract_pdf(path)

        if extension == ".docx":
            return self._extract_docx(path)

        if extension == ".csv":
            return self._extract_csv(path)

        if extension in {".txt", ".md"}:
            return self._extract_text(path)

        raise ExtractionError(f"Unsupported file format: {extension}")

    def _extract_pdf(self, path: Path) -> ExtractedDocument:
        pages = []
        ocr_pages = []

        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise ExtractionError("Password-protected PDFs are not supported")
            if pdf.page_count > self.settings.MAX_PDF_PAGES:
                raise ExtractionError(f"PDF exceeds {self.settings.MAX_PDF_PAGES} pages")

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                page_extraction_method = "native_pdf"

                # A page with very little extractable text may be scanned.
                if len(text) < 30 and self.settings.OCR_ENABLED:
                    pixmap = page.get_pixmap(
                        matrix=pymupdf.Matrix(2, 2),
                        alpha=False,
                    )

                    image = Image.open(
                        io.BytesIO(pixmap.tobytes("png"))
                    )

                    try:
                        recognized = pytesseract.image_to_string(image, lang="eng").strip()
                    except pytesseract.TesseractNotFoundError as exc:
                        if not text:
                            raise ExtractionError(
                                "Scanned page found but Tesseract OCR is not installed"
                            ) from exc
                        recognized = ""

                    if recognized:
                        text = recognized
                        page_extraction_method = "ocr"
                        ocr_pages.append(page_number)

                pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text=text,
                        extraction_method=page_extraction_method,
                    )
                )

        return ExtractedDocument(
            pages=pages,
            page_count=len(pages),
            ocr_pages=ocr_pages,
            extraction_method=(
                "hybrid_ocr" if ocr_pages else "native_pdf"
            ),
        )

    def _extract_docx(self, path: Path) -> ExtractedDocument:
        with zipfile.ZipFile(path) as archive:
            if sum(i.file_size for i in archive.infolist()) > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ExtractionError("DOCX expands beyond the allowed size")

        document = WordDocument(path)

        parts = []

        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text)

        # Preserve table content instead of extracting only paragraphs.
        for table in document.tables:
            for row in table.rows:
                parts.append(
                    " | ".join(cell.text.strip() for cell in row.cells)
                )

        text = "\n".join(parts)
        return ExtractedDocument(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text=text,
                    extraction_method="docx",
                )
            ],
            extraction_method="docx",
        )

    def _extract_csv(self, path: Path) -> ExtractedDocument:
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            rows = list(csv.reader(file))

        text = "\n".join(
            " | ".join(row) for row in rows
        )

        return ExtractedDocument(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text=text,
                    extraction_method="csv",
                )
            ],
            extraction_method="csv",
        )

    def _extract_text(self, path: Path) -> ExtractedDocument:
        text = path.read_text(
            encoding="utf-8-sig",
            errors="replace",
        )

        return ExtractedDocument(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text=text,
                    extraction_method="text",
                )
            ],
            extraction_method="text",
        )

    def _extract_html(self, path: Path) -> ExtractedDocument:
        parser = _VisibleText()
        parser.feed(path.read_text(encoding="utf-8-sig", errors="replace"))
        return ExtractedDocument(
            pages=[ExtractedPage(page_number=1, text="".join(parser.parts).strip(),
                                 extraction_method="html")],
            extraction_method="html",
        )
