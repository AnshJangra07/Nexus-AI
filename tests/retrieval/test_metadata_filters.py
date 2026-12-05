import pytest

from nexus_ai.retrieval.metadata_filters import (
    build_qdrant_filter,
    matches_metadata,
)


def test_matches_department():
    chunk = {
        "metadata": {
            "department": "HR",
            "status": "active",
        }
    }

    assert matches_metadata(
        chunk,
        {"department": "HR"},
    )


def test_rejects_wrong_department():
    chunk = {
        "department": "Finance",
        "status": "active",
    }

    assert not matches_metadata(
        chunk,
        {"department": "HR"},
    )


def test_matches_multiple_filters():
    chunk = {
        "department": "HR",
        "document_type": "policy",
        "status": "active",
        "logical_document_id": "leave-policy",
        "version": 2,
    }

    assert matches_metadata(
        chunk,
        {
            "department": "HR",
            "document_type": "policy",
            "status": "active",
            "logical_document_id": "leave-policy",
            "version": 2,
        },
    )


def test_rejects_wrong_logical_document_or_version():
    chunk = {
        "logical_document_id": "leave-policy",
        "version": 2,
    }

    assert not matches_metadata(
        chunk,
        {"logical_document_id": "other-policy"},
    )
    assert not matches_metadata(
        chunk,
        {"version": 1},
    )


def test_qdrant_filter_supports_logical_id_and_version():
    qdrant_filter = build_qdrant_filter(
        {
            "logical_document_id": "leave-policy",
            "version": 2,
        }
    )

    assert [
        condition.key for condition in qdrant_filter.must
    ] == ["logical_document_id", "version"]


def test_rejects_missing_metadata():
    chunk = {
        "department": "HR",
    }

    assert not matches_metadata(
        chunk,
        {"status": "active"},
    )


def test_rejects_unsupported_filter():
    with pytest.raises(ValueError):
        build_qdrant_filter(
            {"access_level": "confidential"}
        )
