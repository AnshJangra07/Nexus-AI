
import csv
import io
from pathlib import Path

import pymupdf
import pytesseract
from docx import Document as WordDocument
from PIL import Image

from nexus_ai.core.config import get_settings
from nexus_ai.schemas.extraction import ExtractedDocument, ExtractedPage


class DocumentProcessor:
    """Extract readable text from supported enterprise documents."""

    def __init__(self):
        settings = get_settings()
        pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

    def extract(self, file_path: str) -> ExtractedDocument:
        path = Path(file_path)
        extension = path.suffix.lower()

        if extension == ".pdf":
            return self._extract_pdf(path)

        if extension == ".docx":
            return self._extract_docx(path)

        if extension == ".csv":
            return self._extract_csv(path)

        if extension in {".txt", ".md"}:
            return self._extract_text(path)

        raise ValueError(f"Unsupported file format: {extension}")

    def _extract_pdf(self, path: Path) -> ExtractedDocument:
        pages = []
        ocr_pages = []

        with pymupdf.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                page_extraction_method = "native_pdf"

                # A page with very little extractable text may be scanned.
                if len(text) < 30:
                    pixmap = page.get_pixmap(
                        matrix=pymupdf.Matrix(2, 2),
                        alpha=False,
                    )

                    image = Image.open(
                        io.BytesIO(pixmap.tobytes("png"))
                    )

                    text = pytesseract.image_to_string(
                        image,
                        lang="eng",
                    ).strip()
                    page_extraction_method = "ocr"

                    if text:
                        ocr_pages.append(page_number)

                pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text=text,
                        extraction_method=page_extraction_method,
                    )
                )

        return ExtractedDocument(
            document_id=path.stem,
            pages=pages,
            page_count=len(pages),
            ocr_pages=ocr_pages,
            extraction_method=(
                "hybrid_ocr" if ocr_pages else "native_pdf"
            ),
        )

    def _extract_docx(self, path: Path) -> ExtractedDocument:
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
            document_id=path.stem,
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
            document_id=path.stem,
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
            document_id=path.stem,
            pages=[
                ExtractedPage(
                    page_number=1,
                    text=text,
                    extraction_method="text",
                )
            ],
            extraction_method="text",
        )
