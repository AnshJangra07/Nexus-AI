
from nexus_ai.services.document_processor import DocumentProcessor


def test_extract_text_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "NEXUS AI is an enterprise knowledge platform.",
        encoding="utf-8",
    )

    processor = DocumentProcessor()
    result = processor.extract(str(file_path))

    assert "NEXUS AI" in result.text
    assert result.extraction_method == "text"


def test_extract_csv_file(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text(
        "name,department\nAnsh,Engineering\n",
        encoding="utf-8",
    )

    processor = DocumentProcessor()
    result = processor.extract(str(file_path))

    assert "Engineering" in result.text
    assert result.extraction_method == "csv"


def test_extract_docx_file(tmp_path):
    from docx import Document

    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("NEXUS AI document processing test.")
    document.save(file_path)

    processor = DocumentProcessor()
    result = processor.extract(str(file_path))

    assert "NEXUS AI" in result.text
    assert result.extraction_method == "docx"


def test_extract_pdf_preserves_page_provenance(tmp_path):
    import pymupdf

    file_path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    pdf.new_page().insert_text(
        (72, 72),
        "Page one contains enough native text to avoid OCR.",
    )
    pdf.new_page().insert_text(
        (72, 72),
        "Page two contains enough native text to avoid OCR.",
    )
    pdf.save(file_path)
    pdf.close()

    result = DocumentProcessor().extract(str(file_path))

    assert result.page_count == 2
    assert [page.page_number for page in result.pages] == [1, 2]
    assert [page.extraction_method for page in result.pages] == [
        "native_pdf",
        "native_pdf",
    ]
