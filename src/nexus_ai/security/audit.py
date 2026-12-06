"""Hash-chained audit log."""

import hashlib
import json
import threading

from sqlalchemy import select
from sqlalchemy.orm import Session

from nexus_ai.core.logging import request_id_var
from nexus_ai.db.models import AuditEvent, Organization, utcnow

GENESIS = "0" * 64
_lock = threading.Lock()


def _digest(prev_hash: str, event: AuditEvent) -> str:
    body = json.dumps(
        [prev_hash, event.org_id, event.actor_id, event.action, event.resource,
         event.outcome, event.detail, event.request_id, event.created_at],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(body.encode()).hexdigest()


def record(
    session: Session,
    org_id: str,
    actor_id: str | None,
    action: str,
    resource: str = "",
    outcome: str = "success",
    detail: dict | None = None,
) -> None:
    """Append an event and COMMIT, atomically with any pending changes in `session`."""
    with _lock:
        # Row lock serialises appends across processes on PostgreSQL.
        session.execute(
            select(Organization.id).where(Organization.id == org_id).with_for_update()
        )
        previous = session.scalar(
            select(AuditEvent.hash)
            .where(AuditEvent.org_id == org_id)
            .order_by(AuditEvent.id.desc())
            .limit(1)
        )
        event = AuditEvent(
            org_id=org_id,
            actor_id=actor_id,
            action=action,
            resource=resource,
            outcome=outcome,
            detail=detail or {},
            request_id=request_id_var.get(),
            created_at=utcnow().isoformat(),
            prev_hash=previous or GENESIS,
        )
        event.hash = _digest(event.prev_hash, event)
        session.add(event)
        session.commit()


def verify_chain(session: Session, org_id: str) -> dict:
    previous = GENESIS
    count = 0
    query = select(AuditEvent).where(AuditEvent.org_id == org_id).order_by(AuditEvent.id)
    for event in session.scalars(query):
        if event.prev_hash != previous or event.hash != _digest(previous, event):
            return {"valid": False, "checked": count, "broken_at": event.id}
        previous = event.hash
        count += 1
    return {"valid": True, "checked": count, "broken_at": None}
