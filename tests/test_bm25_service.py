from nexus_ai.services.bm25_service import BM25Service


def test_tokenize():
    tokens = BM25Service.tokenize(
        "Project Apollo Budget 2026"
    )

    assert "apollo" in tokens
    assert "budget" in tokens
    assert "2026" in tokens