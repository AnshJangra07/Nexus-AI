from nexus_ai.services.ranking_service import RankingService


def test_rrf_combines_rankings():
    service = RankingService(rrf_k=60)

    dense = [
        {"chunk_id": "A", "text": "Chunk A"},
        {"chunk_id": "B", "text": "Chunk B"},
    ]

    keyword = [
        {"chunk_id": "B", "text": "Chunk B"},
        {"chunk_id": "C", "text": "Chunk C"},
    ]

    results = service.reciprocal_rank_fusion(
        [dense, keyword],
        limit=3,
    )

    assert len(results) == 3
    assert results[0]["chunk_id"] == "B"


def test_rrf_removes_duplicate_chunks():
    service = RankingService()

    dense = [
        {"chunk_id": "A", "text": "Chunk A"},
    ]

    keyword = [
        {"chunk_id": "A", "text": "Chunk A"},
    ]

    results = service.reciprocal_rank_fusion(
        [dense, keyword],
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "A"


def test_rrf_empty_results():
    service = RankingService()

    results = service.reciprocal_rank_fusion(
        [[], []],
    )

    assert results == []