from fastapi import APIRouter, File, UploadFile, status
from nexus_ai.schemas.document import DocumentUploadResponse
from nexus_ai.schemas.search import SearchRequest
from nexus_ai.services.chunking_pipeline import ChunkingPipeline
from nexus_ai.services.document_service import DocumentService
from nexus_ai.services.indexing_service import IndexingService
from nexus_ai.services.processing_service import ProcessingService
from nexus_ai.services.retrieval_service import RetrievalService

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
    file: UploadFile = File(...),
):
    service = DocumentService()
    return await service.upload_document(file)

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