import pymupdf

from nexus_ai.services import chunking_pipeline, processing_service
from nexus_ai.services.chunking_pipeline import ChunkingPipeline
from nexus_ai.services.processing_service import ProcessingService


class InMemoryDocumentRepository:
    def __init__(self, document):
        self.document = document

    def get(self, document_id):
        if self.document["document_id"] != document_id:
            return None
        return self.document

    def update(self, document_id, updates):
        self.document.update(updates)
        return self.document


class InMemoryChunkRepository:
    def save_chunks(self, document_id, chunks):
        self.document_id = document_id
        self.chunks = chunks


def test_page_provenance_survives_extraction_and_chunking(
    tmp_path,
    monkeypatch,
):
    source_path = tmp_path / "policy.pdf"
    pdf = pymupdf.open()
    pdf.new_page().insert_text(
        (72, 72),
        "Page one content. " * 30,
    )
    pdf.new_page().insert_text(
        (72, 72),
        "Page two content. " * 30,
    )
    pdf.save(source_path)
    pdf.close()

    document = {
        "document_id": "revision-2",
        "filename": "policy.pdf",
        "file_type": "pdf",
        "storage_path": str(source_path),
        "status": "uploaded",
        "logical_document_id": "leave-policy",
        "version": 2,
        "metadata": {
            "logical_document_id": "leave-policy",
            "version": 2,
            "department": "HR",
        },
    }
    repository = InMemoryDocumentRepository(document)
    chunk_repository = InMemoryChunkRepository()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        processing_service,
        "DocumentRepository",
        lambda: repository,
    )
    monkeypatch.setattr(
        chunking_pipeline,
        "DocumentRepository",
        lambda: repository,
    )
    monkeypatch.setattr(
        chunking_pipeline,
        "ChunkRepository",
        lambda: chunk_repository,
    )

    processed = ProcessingService().process_document("revision-2")
    assert processed["page_count"] == 2

    chunked = ChunkingPipeline().chunk_document("revision-2")
    assert chunked["chunk_count"] > 0
    assert chunk_repository.document_id == "revision-2"
    assert {chunk.page_number for chunk in chunk_repository.chunks} == {1, 2}
    assert {
        chunk.logical_document_id
        for chunk in chunk_repository.chunks
    } == {"leave-policy"}
    assert {chunk.version for chunk in chunk_repository.chunks} == {2}
    assert {
        chunk.extraction_method
        for chunk in chunk_repository.chunks
    } == {"native_pdf"}
