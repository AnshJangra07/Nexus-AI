from nexus_ai.services.chunking_service import ChunkingService


def test_empty_text_returns_no_chunks():
    service = ChunkingService()

    assert service.create_chunks(
        text="",
        document_id="doc-1",
    ) == []


def test_long_text_creates_multiple_chunks():
    service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_chars=10,
    )

    text = "This is an enterprise document. " * 200

    chunks = service.create_chunks(
        text=text,
        document_id="doc-1",
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk.document_id == "doc-1"
        assert chunk.token_count > 0


def test_chunk_ids_are_deterministic():
    service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_chars=10,
    )

    text = "Enterprise knowledge management. " * 20

    first = service.create_chunks(text, "doc-1")
    second = service.create_chunks(text, "doc-1")

    assert [c.chunk_id for c in first] == [
        c.chunk_id for c in second
    ]


def test_chunk_metadata_is_preserved():
    service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_chars=10,
    )

    chunks = service.create_chunks(
        text="Engineering department knowledge. " * 20,
        document_id="doc-1",
        metadata={"filename": "engineering.txt"},
    )

    assert chunks
    assert chunks[0].metadata["filename"] == "engineering.txt"