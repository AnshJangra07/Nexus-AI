from uuid import uuid4

from qdrant_client import QdrantClient, models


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