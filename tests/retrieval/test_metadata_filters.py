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
    }

    assert matches_metadata(
        chunk,
        {
            "department": "HR",
            "document_type": "policy",
            "status": "active",
        },
    )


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
