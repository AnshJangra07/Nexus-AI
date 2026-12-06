from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from nexus_ai.api.deps import current_principal, get_container, get_session
from nexus_ai.api.schemas import AccessUpdate, SearchRequest
from nexus_ai.container import Container
from nexus_ai.core.errors import Unprocessable
from nexus_ai.retrieval.service import STRATEGIES
from nexus_ai.security.principal import Principal

router = APIRouter(tags=["Documents"])


@router.post("/documents", status_code=202)
def upload(
    file: Annotated[UploadFile, File()],
    title: Annotated[str | None, Form(max_length=200)] = None,
    department: Annotated[str | None, Form(max_length=40)] = None,
    document_type: Annotated[str, Form(max_length=40)] = "general",
    classification: Annotated[str, Form()] = "internal",
    allowed_principals: Annotated[str, Form(description="comma separated, e.g. org or dept:hr")] = "org",
    document_id: Annotated[str | None, Form(description="set to upload a new version")] = None,
    principal: Principal = Depends(current_principal),
    container: Container = Depends(get_container),
    session: Session = Depends(get_session),
):
    return container.documents.upload(
        session, principal, file.file, file.filename or "",
        document_id=document_id, title=title, department=department, document_type=document_type,
        classification=classification,
        allowed_principals=[p.strip() for p in allowed_principals.split(",") if p.strip()])


@router.get("/documents")
def list_documents(principal: Principal = Depends(current_principal),
                   container: Container = Depends(get_container),
                   session: Session = Depends(get_session)):
    return container.documents.list_documents(session, principal)


@router.get("/documents/{document_id}")
def get_document(document_id: str, principal: Principal = Depends(current_principal),
                 container: Container = Depends(get_container),
                 session: Session = Depends(get_session)):
    document = container.documents.get(session, principal, document_id)
    return container.documents.describe(session, document)


@router.post("/documents/{document_id}/versions/{version_id}/activate")
def activate(document_id: str, version_id: str, principal: Principal = Depends(current_principal),
             container: Container = Depends(get_container),
             session: Session = Depends(get_session)):
    return container.documents.activate_version(session, principal, document_id, version_id)


@router.put("/documents/{document_id}/access")
def set_access(document_id: str, body: AccessUpdate, principal: Principal = Depends(current_principal),
               container: Container = Depends(get_container),
               session: Session = Depends(get_session)):
    return container.documents.set_access(session, principal, document_id, body.classification,
                                          body.allowed_principals)


@router.delete("/documents/{document_id}", status_code=204)
def delete(document_id: str, principal: Principal = Depends(current_principal),
           container: Container = Depends(get_container), session: Session = Depends(get_session)):
    container.documents.delete(session, principal, document_id)


@router.post("/search")
def search(body: SearchRequest, principal: Principal = Depends(current_principal),
           container: Container = Depends(get_container), session: Session = Depends(get_session)):
    if body.strategy not in STRATEGIES:
        raise Unprocessable(f"strategy must be one of {STRATEGIES}")
    result = container.retrieval.search(
        session, principal, body.query, body.limit, include_archived=body.include_archived,
        department=body.department, document_type=body.document_type, strategy=body.strategy)
    return {"query": body.query, "degraded": result.degraded, "cache_hit": result.cache_hit,
            "results": [h.to_dict() | {"text": h.text[:600]} for h in result.hits]}
