from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from nexus_ai.schemas.document import DocumentUploadResponse
from nexus_ai.schemas.search import SearchRequest
from nexus_ai.services.chunking_pipeline import ChunkingPipeline
from nexus_ai.services.document_service import DocumentService
from nexus_ai.services.indexing_service import IndexingService
from nexus_ai.services.processing_service import ProcessingService
from nexus_ai.services.retrieval_service import RetrievalService
from nexus_ai.services.versioning import VersioningService

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: Annotated[UploadFile, File()],
    logical_document_id: Annotated[str | None, Form()] = None,
):
    service = DocumentService()
    return await service.upload_document(
        file,
        logical_document_id=logical_document_id,
    )

@router.post("/{document_id}/process")
async def process_document(document_id: str):
    service = ProcessingService()
    return service.process_document(document_id)

@router.post("/{document_id}/chunk")
async def chunk_document(document_id: str):
    pipeline = ChunkingPipeline()
    return pipeline.chunk_document(document_id)


@router.post("/{document_id}/index")
def index_document(document_id: str):
    service = IndexingService()
    return service.index_document(document_id)


@router.post("/{document_id}/activate")
def activate_document(document_id: str):
    service = VersioningService()
    try:
        return service.activate_revision(document_id)
    except ValueError as exc:
        status_code = (
            status.HTTP_404_NOT_FOUND
            if str(exc) == "Document not found"
            else status.HTTP_409_CONFLICT
        )
        raise HTTPException(
            status_code=status_code,
            detail=str(exc),
        ) from exc


@router.post("/search")
def search_documents(request: SearchRequest):
    service = RetrievalService()
    filters = request.filters.model_dump(exclude_none=True)

    return {
        "query": request.query,
        "filters": filters,
        "results": service.search(
            query=request.query,
            limit=request.limit,
            filters=filters,
        ),
    }