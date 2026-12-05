from nexus_ai.retrieval.reranking import RerankingService
from nexus_ai.services import retrieval_service


class FakeCrossEncoder:
    def predict(self, pairs, batch_size, show_progress_bar):
        assert pairs == [
            ("question", "low relevance"),
            ("question", "high relevance"),
        ]
        assert batch_size == 8
        assert show_progress_bar is False
        return [0.1, 0.9]


def test_reranker_sorts_candidates_and_limits_results(monkeypatch):
    monkeypatch.setattr(
        "nexus_ai.retrieval.reranking.CrossEncoder",
        lambda model_name, device: FakeCrossEncoder(),
    )
    service = RerankingService()
    candidates = [
        {"chunk_id": "low", "text": "low relevance"},
        {"chunk_id": "high", "text": "high relevance"},
    ]

    results = service.rerank("question", candidates, top_k=1)

    assert results == [
        {
            "chunk_id": "high",
            "text": "high relevance",
            "rerank_score": 0.9,
        }
    ]
    assert "rerank_score" not in candidates[1]


def test_retrieval_reranks_fused_candidates(monkeypatch):
    dense = [{"chunk_id": "dense", "text": "dense text"}]
    keyword = [{"chunk_id": "keyword", "text": "keyword text"}]
    fused = dense + keyword

    class FakeEmbeddings:
        def embed_query(self, query):
            return [0.25]

    class FakeVectors:
        def search(self, query_vector, limit, filters):
            assert query_vector == [0.25]
            assert limit == 20
            assert filters == {"status": "active"}
            return dense

    class FakeBM25:
        def search(self, query, limit, filters):
            assert query == "question"
            assert limit == 20
            assert filters == {"status": "active"}
            return keyword

    class FakeRanking:
        def __init__(self, rrf_k):
            assert rrf_k == 60

        def reciprocal_rank_fusion(self, ranked_lists, limit):
            assert ranked_lists == [dense, keyword]
            assert limit == 20
            return fused

    class FakeReranker:
        def rerank(self, query, candidates, top_k):
            assert query == "question"
            assert candidates == fused
            assert top_k == 1
            return [{"chunk_id": "keyword", "text": "keyword text"}]

    monkeypatch.setattr(
        retrieval_service,
        "get_embedding_service",
        lambda: FakeEmbeddings(),
    )
    monkeypatch.setattr(
        retrieval_service,
        "get_vector_repository",
        lambda: FakeVectors(),
    )
    monkeypatch.setattr(retrieval_service, "BM25Service", FakeBM25)
    monkeypatch.setattr(retrieval_service, "RankingService", FakeRanking)
    monkeypatch.setattr(
        retrieval_service,
        "get_reranking_service",
        lambda: FakeReranker(),
    )

    service = retrieval_service.RetrievalService()

    assert service.search("question", limit=1) == [
        {"chunk_id": "keyword", "text": "keyword text"}
    ]
