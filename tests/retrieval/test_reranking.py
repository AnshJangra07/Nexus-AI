from unittest.mock import Mock

from nexus_ai.retrieval.reranking import RerankingService


def test_reranking_sorts_by_score():
    service = RerankingService.__new__(RerankingService)

    service.model = Mock()

    service.model.predict.return_value = [
        0.30,
        0.95,
        0.60,
    ]

    candidates = [
        {"chunk_id": "a", "text": "Annual leave policy"},
        {"chunk_id": "b", "text": "Parental leave policy"},
        {"chunk_id": "c", "text": "Employee benefits"},
    ]

    results = service.rerank(
        query="What is the parental leave policy?",
        candidates=candidates,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "b"
    assert results[1]["chunk_id"] == "c"


def test_reranking_handles_empty_candidates():
    service = RerankingService.__new__(RerankingService)

    results = service.rerank(
        query="Test question",
        candidates=[],
    )

    assert results == []


def test_reranking_preserves_original_metadata():
    service = RerankingService.__new__(RerankingService)

    service.model = Mock()
    service.model.predict.return_value = [0.90]

    candidates = [
        {
            "chunk_id": "chunk-1",
            "document_id": "doc-1",
            "text": "Company leave policy",
            "page_number": 3,
        }
    ]

    results = service.rerank(
        query="Leave policy",
        candidates=candidates,
    )

    assert results[0]["document_id"] == "doc-1"
    assert results[0]["page_number"] == 3
    assert "rerank_score" in results[0]