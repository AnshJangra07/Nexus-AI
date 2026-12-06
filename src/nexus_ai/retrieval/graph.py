"""A lightweight entity graph: chunks are connected when they cite the same named artifact.

Entities are reference codes (e.g. FIN-CN-014) and titled artifacts (e.g. "Refund Policy").
This is rule-based co-occurrence, not an LLM-built knowledge graph.
"""

import re
from collections import Counter

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from nexus_ai.db.models import ChunkEntity

_CODE = re.compile(r"\b[A-Z]{2,6}(?:-[A-Z]{2,6})*-\d{2,5}\b")
_TITLED = re.compile(
    r"\b(?:[A-Z][a-z]+ ){1,3}(?:Policy|Announcement|Memo|Standard|Agreement|Handbook|Runbook)\b"
)
MAX_ENTITY_FANOUT = 25


def extract_codes(text: str) -> set[str]:
    return set(_CODE.findall(text))


def extract_entities(text: str) -> set[str]:
    titled = {re.sub(r"^(The|This|Our|A|An) ", "", m.group()).lower() for m in _TITLED.finditer(text)}
    return {e[:80] for e in extract_codes(text) | titled}


def neighbours(
    session: Session, org_id: str, seed_ids: list[str], allowed_ids: set[str], limit: int
) -> list[tuple[str, float]]:
    """Authorized chunks sharing a selective entity with the seed chunks."""
    if not seed_ids:
        return []
    entities = session.scalars(
        select(ChunkEntity.entity).where(ChunkEntity.chunk_id.in_(seed_ids)).distinct()
    ).all()
    if not entities:
        return []
    selective = session.scalars(
        select(ChunkEntity.entity)
        .where(ChunkEntity.org_id == org_id, ChunkEntity.entity.in_(entities))
        .group_by(ChunkEntity.entity)
        .having(func.count() <= MAX_ENTITY_FANOUT)
    ).all()
    rows = session.scalars(
        select(ChunkEntity.chunk_id).where(
            ChunkEntity.org_id == org_id, ChunkEntity.entity.in_(selective)
        )
    ).all()
    shared = Counter(c for c in rows if c in allowed_ids and c not in seed_ids)
    ranked = sorted(shared.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return [(chunk_id, float(count)) for chunk_id, count in ranked]
