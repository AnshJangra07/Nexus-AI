from typing import Any

from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
)

FILTERABLE_FIELDS = {
    "department",
    "document_type",
    "status",
    "document_id",
    "logical_document_id",
    "version",
}


def build_qdrant_filter(
    filters: dict[str, Any],
) -> Filter:
    conditions = []

    for field, value in filters.items():
        if value is None:
            continue

        if field not in FILTERABLE_FIELDS:
            raise ValueError(
                f"Unsupported metadata filter: {field}"
            )

        conditions.append(
            FieldCondition(
                key=field,
                match=MatchValue(value=value),
            )
        )

    return Filter(must=conditions)


def matches_metadata(
    chunk: dict[str, Any],
    filters: dict[str, Any],
) -> bool:
    metadata = chunk.get("metadata") or {}

    for field, expected_value in filters.items():
        if expected_value is None:
            continue

        if field not in FILTERABLE_FIELDS:
            raise ValueError(
                f"Unsupported metadata filter: {field}"
            )

        actual_value = chunk.get(field, metadata.get(field))
        if actual_value != expected_value:
            return False

    return True