from nexus_ai.services.bm25_service import BM25Service


def test_search_filters_chunks_before_bm25_indexing(monkeypatch):
    chunks = [
        {
            "chunk_id": "matching",
            "text": "leave policy",
            "logical_document_id": "leave-policy",
            "version": 2,
        },
        {
            "chunk_id": "wrong-document",
            "text": "leave policy",
            "logical_document_id": "other-policy",
            "version": 2,
        },
        {
            "chunk_id": "wrong-version",
            "text": "leave policy",
            "logical_document_id": "leave-policy",
            "version": 1,
        },
    ]

    class RecordingBM25:
        def __init__(self, corpus):
            self.corpus = corpus

        def get_scores(self, query_tokens):
            return [1.0] * len(self.corpus)

    monkeypatch.setattr(
        "nexus_ai.services.bm25_service.BM25Okapi",
        RecordingBM25,
    )
    service = BM25Service()
    service.repository.get_all_chunks = lambda: chunks

    results = service.search(
        "leave",
        filters={
            "logical_document_id": "leave-policy",
            "version": 2,
        },
    )

    assert [result["chunk_id"] for result in results] == ["matching"]


def test_tokenize():
    tokens = BM25Service.tokenize(
        "Project Apollo Budget 2026"
    )

    assert "apollo" in tokens
    assert "budget" in tokens
    assert "2026" in tokens