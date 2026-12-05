
from pathlib import Path

from nexus_ai.services.document_processor import DocumentProcessor


def test_extract_text_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "NEXUS AI is an enterprise knowledge platform.",
        encoding="utf-8",
    )

    processor = DocumentProcessor()
    result = processor.extract(str(file_path))

    assert "NEXUS AI" in result["text"]
    assert result["extraction_method"] == "text"


def test_extract_csv_file(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text(
        "name,department\nAnsh,Engineering\n",
        encoding="utf-8",
    )

    processor = DocumentProcessor()
    result = processor.extract(str(file_path))

    assert "Engineering" in result["text"]
    assert result["extraction_method"] == "csv"


def test_extract_docx_file(tmp_path):
    from docx import Document

    file_path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("NEXUS AI document processing test.")
    document.save(file_path)

    processor = DocumentProcessor()
    result = processor.extract(str(file_path))

    assert "NEXUS AI" in result["text"]
    assert result["extraction_method"] == "docx"
