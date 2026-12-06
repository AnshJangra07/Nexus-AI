"""Composition root: builds every service once and wires dependencies explicitly."""

import logging
from dataclasses import dataclass

from nexus_ai.agents.runtime import AgentRuntime
from nexus_ai.cache.backend import CacheBackend, MemoryCache, RedisCache, ResilientCache
from nexus_ai.cache.layers import Cache
from nexus_ai.core.config import Settings, get_settings
from nexus_ai.db.session import Database
from nexus_ai.gateway.providers import build_providers
from nexus_ai.gateway.service import LLMGateway, RemoteGateway
from nexus_ai.ingestion.documents import DocumentService
from nexus_ai.ingestion.jobs import JobQueue
from nexus_ai.ingestion.pipeline import IngestionPipeline
from nexus_ai.ingestion.storage import ObjectStorage, build_storage
from nexus_ai.ingestion.worker import Worker
from nexus_ai.observability.tracing import configure_tracing
from nexus_ai.retrieval.embeddings import Embedder, build_embedder
from nexus_ai.retrieval.reranking import build_reranker
from nexus_ai.retrieval.service import RetrievalService
from nexus_ai.retrieval.vector_store import VectorStore
from nexus_ai.tools.backend import ToolBackend, hr_backend
from nexus_ai.tools.service import ToolService

logger = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    db: Database
    backend: CacheBackend
    cache: Cache
    storage: ObjectStorage
    embedder: Embedder
    vectors: VectorStore
    retrieval: RetrievalService
    documents: DocumentService
    pipeline: IngestionPipeline
    queue: JobQueue
    worker: Worker
    gateway: LLMGateway | RemoteGateway
    tools: ToolService
    agent: AgentRuntime

    def close(self) -> None:
        self.worker.stop_event.set()
        self.vectors.close()
        self.db.dispose()


def build_cache_backend(settings: Settings) -> CacheBackend:
    if settings.REDIS_URL:
        return ResilientCache(RedisCache(settings.REDIS_URL))
    return MemoryCache()


def build_container(settings: Settings | None = None, *, tool_backend: ToolBackend | None = None,
                    gateway=None, storage: ObjectStorage | None = None) -> Container:
    settings = settings or get_settings()
    configure_tracing(settings.OTEL_EXPORTER_OTLP_ENDPOINT, "nexus-ai")
    db = Database(settings.DATABASE_URL)
    if settings.AUTO_CREATE_SCHEMA:
        db.create_schema()
    backend = build_cache_backend(settings)
    cache = Cache(backend, settings.CACHE_TTL_SECONDS, settings.CACHE_ENABLED)
    embedder = build_embedder(settings)
    vectors = VectorStore(settings, embedder.dimension)
    storage = storage or build_storage(settings)
    retrieval = RetrievalService(settings, vectors, embedder, build_reranker(settings), cache)
    pipeline = IngestionPipeline(settings, db, storage, vectors, embedder)
    queue = JobQueue(db, settings.JOB_BACKOFF_SECONDS, settings.JOB_LOCK_TIMEOUT_SECONDS)
    worker = Worker(queue, pipeline)
    if gateway is None:
        if settings.LLM_GATEWAY_URL:
            gateway = RemoteGateway(settings.LLM_GATEWAY_URL, settings.GATEWAY_API_KEY, cache)
        else:
            gateway = LLMGateway(settings, build_providers(settings), cache, backend, db)
    if tool_backend is None and settings.TOOLS_ENABLED:
        tool_backend = hr_backend(settings.HR_DATA_FILE, settings.HR_LEDGER_FILE)
    tools = ToolService(tool_backend)
    return Container(
        settings, db, backend, cache, storage, embedder, vectors, retrieval,
        DocumentService(settings, storage, vectors), pipeline, queue, worker, gateway, tools,
        AgentRuntime(settings, db, retrieval, gateway, tools, cache))
