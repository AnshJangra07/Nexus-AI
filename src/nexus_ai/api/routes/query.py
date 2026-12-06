from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from nexus_ai.api.deps import current_principal, get_container, get_session
from nexus_ai.api.schemas import DecisionRequest, QueryRequest
from nexus_ai.container import Container
from nexus_ai.core.errors import NotFound
from nexus_ai.db.models import QueryRun
from nexus_ai.security.principal import Principal

router = APIRouter(tags=["Agent"])


@router.post("/query")
def ask(body: QueryRequest, principal: Principal = Depends(current_principal),
        container: Container = Depends(get_container)):
    return container.agent.answer(principal, body.question)


def _run(r: QueryRun) -> dict:
    return {"id": r.id, "question": r.question, "answer": r.answer, "status": r.status,
            "mode": r.mode, "cache_hit": r.cache_hit, "citations": r.citations, "trace": r.trace,
            "latency_ms": r.latency_ms, "created_at": r.created_at.isoformat()}


@router.get("/queries")
def history(principal: Principal = Depends(current_principal),
            session: Session = Depends(get_session)):
    rows = session.scalars(select(QueryRun).where(QueryRun.user_id == principal.user_id)
                           .order_by(QueryRun.created_at.desc()).limit(50))
    return [_run(r) for r in rows]


@router.get("/queries/{query_id}")
def get_query(query_id: str, principal: Principal = Depends(current_principal),
              session: Session = Depends(get_session)):
    run = session.get(QueryRun, query_id)
    if run is None or run.user_id != principal.user_id:
        raise NotFound("Query not found")
    return _run(run)


@router.get("/tools")
def tools(principal: Principal = Depends(current_principal),
          container: Container = Depends(get_container)):
    return container.tools.catalog(principal)


@router.get("/approvals")
def approvals(principal: Principal = Depends(current_principal),
              container: Container = Depends(get_container),
              session: Session = Depends(get_session)):
    return container.tools.list_approvals(session, principal)


@router.post("/approvals/{approval_id}/decide")
def decide(approval_id: str, body: DecisionRequest, principal: Principal = Depends(current_principal),
           container: Container = Depends(get_container), session: Session = Depends(get_session)):
    return container.tools.decide(session, principal, approval_id, body.approve)
