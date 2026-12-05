from uuid import uuid4

from qdrant_client import QdrantClient, models

from nexus_ai.core.config import get_settings
from nexus_ai.repositories.vector_repository import VectorRepository


def test_qdrant_vector_storage(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))

    collection = "test_collection"

    client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(
            size=3,
            distance=models.Distance.COSINE,
        ),
    )

    point_id = str(uuid4())

    client.upsert(
        collection_name=collection,
        points=[
            models.PointStruct(
                id=point_id,
                vector=[0.1, 0.2, 0.3],
                payload={
                    "text": "Enterprise knowledge management",
                    "document_id": "doc-1",
                },
            )
        ],
        wait=True,
    )

    results = client.query_points(
        collection_name=collection,
        query=[0.1, 0.2, 0.3],
        limit=1,
        with_payload=True,
    ).points

    assert len(results) == 1
    assert results[0].id == point_id
    assert results[0].payload["document_id"] == "doc-1"

    client.close()


def test_vector_search_filters_by_logical_id_and_version(
    tmp_path,
    monkeypatch,
):
    point_ids = [str(uuid4()) for _ in range(3)]
    settings = get_settings()
    monkeypatch.setattr(settings, "QDRANT_PATH", str(tmp_path))
    monkeypatch.setattr(
        settings,
        "QDRANT_COLLECTION",
        "version_filter_test",
    )
    repository = VectorRepository(vector_size=3)
    repository.upsert_chunks(
        [
            {
                "chunk_id": point_ids[0],
                "vector": [0.1, 0.2, 0.3],
                "payload": {
                    "chunk_id": "matching",
                    "logical_document_id": "leave-policy",
                    "version": 2,
                    "status": "active",
                },
            },
            {
                "chunk_id": point_ids[1],
                "vector": [0.1, 0.2, 0.3],
                "payload": {
                    "chunk_id": "wrong-version",
                    "logical_document_id": "leave-policy",
                    "version": 1,
                    "status": "active",
                },
            },
            {
                "chunk_id": point_ids[2],
                "vector": [0.1, 0.2, 0.3],
                "payload": {
                    "chunk_id": "wrong-document",
                    "logical_document_id": "other-policy",
                    "version": 2,
                    "status": "active",
                },
            },
        ]
    )

    results = repository.search(
        query_vector=[0.1, 0.2, 0.3],
        limit=10,
        filters={
            "logical_document_id": "leave-policy",
            "version": 2,
            "status": "active",
        },
    )

    assert [result["chunk_id"] for result in results] == ["matching"]
    repository.close()