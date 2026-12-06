from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from nexus_ai.api.deps import current_principal, get_session
from nexus_ai.core.errors import Conflict, NotFound
from nexus_ai.db.models import AuditEvent, IngestionJob, LLMCall, utcnow
from nexus_ai.security import audit
from nexus_ai.security.principal import Principal

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.get("/jobs")
def jobs(status: str | None = None, principal: Principal = Depends(current_principal),
         session: Session = Depends(get_session)):
    principal.require("jobs:manage")
    query = select(IngestionJob).where(IngestionJob.org_id == principal.org_id)
    if status:
        query = query.where(IngestionJob.status == status)
    rows = session.scalars(query.order_by(IngestionJob.created_at.desc()).limit(100))
    return [{"id": j.id, "version_id": j.version_id, "status": j.status, "attempts": j.attempts,
             "max_attempts": j.max_attempts, "error": j.error} for j in rows]


@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: str, principal: Principal = Depends(current_principal),
              session: Session = Depends(get_session)):
    """Re-queue a dead-lettered job."""
    principal.require("jobs:manage")
    job = session.get(IngestionJob, job_id)
    if job is None or job.org_id != principal.org_id:
        raise NotFound("Job not found")
    if job.status != "dead":
        raise Conflict("Only dead-lettered jobs can be retried")
    job.status, job.attempts, job.error, job.run_after = "queued", 0, None, utcnow()
    from nexus_ai.db.models import DocumentVersion
    version = session.get(DocumentVersion, job.version_id)
    if version:
        version.status, version.error = "queued", None
    audit.record(session, principal.org_id, principal.user_id, "job.retry", job.id)
    return {"id": job.id, "status": job.status}


@router.get("/audit")
def audit_log(limit: int = 100, principal: Principal = Depends(current_principal),
              session: Session = Depends(get_session)):
    principal.require("audit:read")
    rows = session.scalars(select(AuditEvent).where(AuditEvent.org_id == principal.org_id)
                           .order_by(AuditEvent.id.desc()).limit(min(limit, 500)))
    return [{"id": e.id, "time": e.created_at, "actor": e.actor_id, "action": e.action,
             "resource": e.resource, "outcome": e.outcome, "detail": e.detail,
             "request_id": e.request_id} for e in rows]


@router.get("/audit/verify")
def verify_audit(principal: Principal = Depends(current_principal),
                 session: Session = Depends(get_session)):
    principal.require("audit:read")
    return audit.verify_chain(session, principal.org_id)


@router.get("/usage")
def usage(principal: Principal = Depends(current_principal),
          session: Session = Depends(get_session)):
    principal.require("usage:read")
    rows = session.execute(
        select(LLMCall.provider, LLMCall.model, LLMCall.status, func.count(),
               func.sum(LLMCall.prompt_tokens), func.sum(LLMCall.completion_tokens),
               func.sum(LLMCall.cost_usd), func.avg(LLMCall.latency_ms))
        .where(LLMCall.org_id == principal.org_id)
        .group_by(LLMCall.provider, LLMCall.model, LLMCall.status))
    return [{"provider": p, "model": m, "status": s, "calls": n, "prompt_tokens": int(pt or 0),
             "completion_tokens": int(ct or 0), "cost_usd": round(float(c or 0), 6),
             "avg_latency_ms": int(lat or 0)} for p, m, s, n, pt, ct, c, lat in rows]
