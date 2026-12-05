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


def test_page_one_number_is_retained():
    service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_chars=10,
    )
    chunks = service.create_chunks(
        text="Page one policy content. " * 20,
        document_id="logical-policy",
        metadata={"page_number": 1},
    )

    assert chunks
    assert all(chunk.page_number == 1 for chunk in chunks)


def test_page_two_number_is_retained():
    service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_chars=10,
    )
    chunks = service.create_chunks(
        text="Page two policy content. " * 20,
        document_id="logical-policy",
        metadata={"page_number": 2},
    )

    assert chunks
    assert all(chunk.page_number == 2 for chunk in chunks)


def test_chunks_retain_logical_document_id_version_and_extraction_method():
    service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_chars=10,
    )
    chunks = service.create_chunks(
        text="Versioned policy content. " * 20,
        document_id="logical-policy",
        metadata={
            "logical_document_id": "logical-policy",
            "version": 3,
            "extraction_method": "native_pdf",
        },
    )

    assert chunks
    assert all(chunk.document_id == "logical-policy" for chunk in chunks)
    assert all(
        chunk.metadata["logical_document_id"] == "logical-policy"
        for chunk in chunks
    )
    assert all(chunk.metadata["version"] == 3 for chunk in chunks)
    assert all(
        chunk.metadata["extraction_method"] == "native_pdf"
        for chunk in chunks
    )


def test_different_revisions_have_different_chunk_ids():
    service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_chars=10,
    )
    text = "Same policy text across revisions. " * 20
    first_revision = service.create_chunks(
        text=text,
        document_id="logical-policy",
        metadata={"version": 1},
    )
    second_revision = service.create_chunks(
        text=text,
        document_id="logical-policy",
        metadata={"version": 2},
    )

    assert first_revision
    assert second_revision
    assert {
        chunk.chunk_id for chunk in first_revision
    }.isdisjoint(
        chunk.chunk_id for chunk in second_revision
    )


def test_ocr_and_native_extraction_methods_are_preserved():
    service = ChunkingService(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_chars=10,
    )
    text = "Extracted policy content. " * 20

    for extraction_method in ("ocr", "native_pdf"):
        chunks = service.create_chunks(
            text=text,
            document_id="logical-policy",
            metadata={"extraction_method": extraction_method},
        )

        assert chunks
        assert all(
            chunk.metadata["extraction_method"] == extraction_method
            for chunk in chunks
        )