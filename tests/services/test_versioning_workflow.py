import asyncio
from io import BytesIO

from fastapi import UploadFile

from nexus_ai.core.config import get_settings
from nexus_ai.repositories.chunk_repository import ChunkRepository
from nexus_ai.repositories.document_repository import DocumentRepository
from nexus_ai.repositories.vector_repository import VectorRepository
from nexus_ai.services import bm25_service, indexing_service
from nexus_ai.services.bm25_service import BM25Service
from nexus_ai.services.chunking_pipeline import ChunkingPipeline
from nexus_ai.services.document_service import DocumentService
from nexus_ai.services.indexing_service import IndexingService
from nexus_ai.services.processing_service import ProcessingService
from nexus_ai.services.versioning import VersioningService


class TestEmbeddingService:
    dimension = 3
    model_name = "test-embedding-model"

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class PositiveBM25:
    def __init__(self, corpus):
        self.corpus = corpus

    def get_scores(self, query_tokens):
        return [1.0] * len(self.corpus)


def test_upload_index_activate_and_search_latest_revision(
    tmp_path,
    monkeypatch,
):
    settings = get_settings()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "METADATA_DIR", str(tmp_path / "metadata"))
    monkeypatch.setattr(settings, "QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setattr(
        settings,
        "QDRANT_COLLECTION",
        "revision_workflow_test",
    )
    monkeypatch.chdir(tmp_path)

    documents = DocumentRepository()
    chunks = ChunkRepository()
    vectors = VectorRepository(vector_size=3)
    monkeypatch.setattr(
        indexing_service,
        "get_embedding_service",
        lambda: TestEmbeddingService(),
    )
    monkeypatch.setattr(
        indexing_service,
        "get_vector_repository",
        lambda: vectors,
    )

    upload_service = DocumentService()
    versioning = VersioningService(documents, chunks, vectors)

    async def upload(content, logical_document_id=None):
        file = UploadFile(
            filename="leave-policy.txt",
            file=BytesIO(content),
        )
        return await upload_service.upload_document(
            file,
            logical_document_id=logical_document_id,
        )

    first = asyncio.run(
        upload(
            ("Leave policy revision one. " * 120).encode("utf-8")
        )
    )
    first_document_id = first["document_id"]
    logical_document_id = first["logical_document_id"]
    assert first["version"] == 1

    ProcessingService().process_document(first_document_id)
    ChunkingPipeline().chunk_document(first_document_id)
    IndexingService().index_document(first_document_id)
    versioning.activate_revision(first_document_id)

    second = asyncio.run(
        upload(
            (("Leave policy revision two. " * 120).encode("utf-8")),
            logical_document_id=logical_document_id,
        )
    )
    second_document_id = second["document_id"]
    assert second["version"] == 2

    ProcessingService().process_document(second_document_id)
    ChunkingPipeline().chunk_document(second_document_id)
    IndexingService().index_document(second_document_id)
    versioning.activate_revision(second_document_id)

    assert documents.get(first_document_id)["status"] == "archived"
    assert documents.get(second_document_id)["status"] == "active"
    assert {
        chunk["status"] for chunk in chunks.get_chunks(first_document_id)
    } == {"archived"}
    assert {
        chunk["status"] for chunk in chunks.get_chunks(second_document_id)
    } == {"active"}

    dense_results = vectors.search(
        query_vector=[1.0, 0.0, 0.0],
        limit=20,
        filters={
            "logical_document_id": logical_document_id,
            "status": "active",
        },
    )
    assert dense_results
    assert {result["document_id"] for result in dense_results} == {
        second_document_id
    }
    assert {result["version"] for result in dense_results} == {2}

    monkeypatch.setattr(
        bm25_service,
        "BM25Okapi",
        PositiveBM25,
    )
    keyword_results = BM25Service().search(
        "leave policy",
        filters={
            "logical_document_id": logical_document_id,
            "status": "active",
        },
    )
    assert keyword_results
    assert {result["document_id"] for result in keyword_results} == {
        second_document_id
    }

    vectors.close()
