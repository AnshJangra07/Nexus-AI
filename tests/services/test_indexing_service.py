from nexus_ai.services import indexing_service
from nexus_ai.services.indexing_service import IndexingService


class InMemoryDocumentRepository:
    def __init__(self):
        self.document = {
            "document_id": "revision-2",
            "status": "chunked",
            "logical_document_id": "leave-policy",
            "version": 2,
            "metadata": {
                "logical_document_id": "stale-id",
                "version": 1,
                "department": "HR",
            },
        }

    def get(self, document_id):
        return self.document if document_id == "revision-2" else None

    def update(self, document_id, updates):
        self.document.update(updates)
        return self.document


class InMemoryChunkRepository:
    def update_document_status(self, document_id, status):
        self.updated_status = status

    def get_chunks(self, document_id):
        return [
            {
                "chunk_id": "chunk-1",
                "chunk_index": 0,
                "text": "Leave policy content",
                "token_count": 4,
                "logical_document_id": "leave-policy",
                "version": 2,
                "page_number": 3,
                "extraction_method": "ocr",
                "metadata": {
                    "logical_document_id": "leave-policy",
                    "version": 2,
                    "page_number": 3,
                    "extraction_method": "ocr",
                    "department": "HR",
                },
            }
        ]


class InMemoryEmbeddingService:
    dimension = 3
    model_name = "test-embedding-model"

    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class InMemoryVectorRepository:
    def upsert_chunks(self, points):
        self.points = points


def test_indexing_preserves_version_and_page_provenance(monkeypatch):
    documents = InMemoryDocumentRepository()
    vectors = InMemoryVectorRepository()
    monkeypatch.setattr(
        indexing_service,
        "DocumentRepository",
        lambda: documents,
    )
    monkeypatch.setattr(
        indexing_service,
        "ChunkRepository",
        InMemoryChunkRepository,
    )
    monkeypatch.setattr(
        indexing_service,
        "get_embedding_service",
        lambda: InMemoryEmbeddingService(),
    )
    monkeypatch.setattr(
        indexing_service,
        "get_vector_repository",
        lambda: vectors,
    )

    IndexingService().index_document("revision-2")

    payload = vectors.points[0]["payload"]
    assert payload["logical_document_id"] == "leave-policy"
    assert payload["version"] == 2
    assert payload["page_number"] == 3
    assert payload["extraction_method"] == "ocr"
    assert payload["status"] == "archived"
