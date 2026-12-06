"""Permission-aware hybrid retrieval.

Order of operations (the security property of this module):
  1. resolve the versions the caller may read, from the relational database;
  2. pre-filter the vector query and restrict BM25 and graph expansion to that set;
  3. hydrate text only for ids inside the set (the database is authoritative, so a stale
     vector payload can never leak content).
"""

import logging
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from nexus_ai.cache.layers import Cache
from nexus_ai.core.config import Settings
from nexus_ai.db.models import Chunk, Document, DocumentVersion, Organization
from nexus_ai.observability.metrics import DEGRADED
from nexus_ai.observability.tracing import span
from nexus_ai.retrieval import graph
from nexus_ai.retrieval.bm25 import BM25Index
from nexus_ai.retrieval.embeddings import Embedder
from nexus_ai.retrieval.fusion import RankingService
from nexus_ai.retrieval.reranking import Reranker
from nexus_ai.retrieval.vector_store import SearchScope, VectorStore
from nexus_ai.security.principal import Principal

logger = logging.getLogger(__name__)
CANDIDATES = 20
STRATEGIES = ("dense", "bm25", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    version_id: str
    title: str
    version: int
    version_status: str
    department: str
    page_number: int | None
    text: str
    score: float
    injection_score: float = 0.0
    dense_score: float = 0.0
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SearchResult:
    hits: list[Hit]
    degraded: list[str] = field(default_factory=list)
    cache_hit: bool = False


class RetrievalService:
    def __init__(self, settings: Settings, vectors: VectorStore, embedder: Embedder,
                 reranker: Reranker, cache: Cache):
        self.settings = settings
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker
        self.cache = cache
        self.fusion = RankingService()
        self._indexes: OrderedDict[tuple[str, int], BM25Index] = OrderedDict()
        self._lock = threading.Lock()

    def epochs(self, session: Session, org_id: str) -> tuple[int, int]:
        row = session.execute(
            select(Organization.corpus_epoch, Organization.acl_epoch)
            .where(Organization.id == org_id)
        ).one()
        return row.corpus_epoch, row.acl_epoch

    def embed_query(self, text: str) -> list[float]:
        # Embeddings depend only on the model and the text, so this layer is tenant independent.
        vector = self.cache.get("embedding", self.embedder.model_name, text)
        if vector is None:
            vector = self.embedder.embed_query(text)
            self.cache.set("embedding", vector, self.embedder.model_name, text, ttl=86_400)
        return vector

    def authorized_versions(self, session: Session, scope: SearchScope) -> dict[str, dict]:
        principal = scope.principal
        key = (principal.scope_hash, self.epochs(session, principal.org_id), scope.statuses,
               scope.department, scope.document_type, scope.document_id, scope.version_id)
        cached = self.cache.get("metadata", *key)
        if cached is not None:
            return cached
        query = (
            select(DocumentVersion, Document)
            .join(Document, Document.id == DocumentVersion.document_id)
            .where(
                Document.org_id == principal.org_id,
                Document.deleted_at.is_(None),
                Document.classification <= principal.clearance,
                DocumentVersion.status.in_(scope.statuses),
            )
        )
        for column, value in ((Document.department, scope.department),
                              (Document.document_type, scope.document_type),
                              (Document.id, scope.document_id),
                              (DocumentVersion.id, scope.version_id)):
            if value:
                query = query.where(column == value)
        allowed = {
            version.id: {
                "document_id": document.id, "title": document.title, "version": version.version,
                "status": version.status, "department": document.department,
            }
            for version, document in session.execute(query)
            if principal.can_read(document.org_id, document.classification,
                                  document.allowed_principals)
        }
        self.cache.set("metadata", allowed, *key)
        return allowed

    def _bm25_index(self, session: Session, org_id: str) -> BM25Index:
        key = (org_id, self.epochs(session, org_id)[0])
        with self._lock:
            if key in self._indexes:
                self._indexes.move_to_end(key)
                return self._indexes[key]
        rows = session.execute(
            select(Chunk.id, Chunk.version_id, Chunk.text)
            .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
            .where(Chunk.org_id == org_id, DocumentVersion.status.in_(("active", "archived")))
        ).all()
        index = BM25Index([tuple(r) for r in rows])
        with self._lock:
            self._indexes[key] = index
            while len(self._indexes) > 8:
                self._indexes.popitem(last=False)
        return index

    def search(
        self,
        session: Session,
        principal: Principal,
        query: str,
        limit: int = 5,
        *,
        include_archived: bool = False,
        department: str | None = None,
        document_type: str | None = None,
        document_id: str | None = None,
        version_id: str | None = None,
        strategy: str = "hybrid_rerank",
    ) -> SearchResult:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        statuses = ("active", "archived") if include_archived else ("active",)
        scope = SearchScope(principal, statuses, department, document_type, document_id, version_id)
        allowed = self.authorized_versions(session, scope)
        if not allowed:
            return SearchResult([])

        key = (principal.scope_hash, self.epochs(session, principal.org_id), query, limit,
               statuses, department, document_type, document_id, version_id, strategy,
               self.embedder.model_name, self.reranker.name)
        if (cached := self.cache.get("retrieval", *key)) is not None:
            hits = self._hydrate(session, allowed, [(c, s) for c, s, _, _ in cached],
                                 {c: src for c, _, src, _ in cached},
                                 {c: d for c, _, _, d in cached})
            return SearchResult(hits, cache_hit=True)

        degraded: list[str] = []
        ranked: dict[str, list[tuple[str, float]]] = {}
        if strategy != "bm25":
            with span("retrieval.dense"):
                try:
                    ranked["dense"] = self.vectors.search(self.embed_query(query), scope, CANDIDATES)
                except Exception as exc:
                    # Controlled fallback: keyword search still works without the vector store.
                    logger.error("dense retrieval failed: %s", exc)
                    DEGRADED.labels("vector_store").inc()
                    degraded.append("vector_store")
        if strategy != "dense" or degraded:
            with span("retrieval.bm25"):
                index = self._bm25_index(session, principal.org_id)
                ranked["bm25"] = index.search(query, set(allowed), CANDIDATES)

        fused = self.fusion.reciprocal_rank_fusion(list(ranked.values()), limit=CANDIDATES)
        sources = {c: [name for name, lst in ranked.items() if any(i == c for i, _ in lst)]
                   for c, _ in fused}

        if self.settings.GRAPH_EXPANSION and strategy == "hybrid_rerank":
            with span("retrieval.graph"):
                allowed_chunks = set(session.scalars(
                    select(Chunk.id).where(Chunk.version_id.in_(list(allowed)))
                ))
                for chunk_id, _ in graph.neighbours(
                    session, principal.org_id, [c for c, _ in fused[:3]], allowed_chunks, 5
                ):
                    if chunk_id not in sources:
                        fused.append((chunk_id, 1 / (self.fusion.rrf_k + CANDIDATES)))
                        sources[chunk_id] = ["graph"]
                    else:
                        sources[chunk_id].append("graph")

        hits = self._hydrate(session, allowed, fused, sources, dict(ranked.get("dense", [])))
        if strategy == "hybrid_rerank" and hits:
            with span("retrieval.rerank"):
                scores = self.reranker.score(query, [f"{h.title}. {h.text}" for h in hits])
                if scores is not None:
                    for hit, score in zip(hits, scores, strict=True):
                        hit.score = score
                    hits.sort(key=lambda h: -h.score)
        hits = hits[:limit]
        if not degraded:
            self.cache.set("retrieval", [[h.chunk_id, h.score, h.sources, h.dense_score] for h in hits],
                           *key)
        return SearchResult(hits, degraded)

    def _hydrate(self, session: Session, allowed: dict, ranked: list[tuple[str, float]],
                 sources: dict[str, list[str]], dense: dict[str, float]) -> list[Hit]:
        ids = [c for c, _ in ranked]
        rows = {c.id: c for c in session.scalars(select(Chunk).where(Chunk.id.in_(ids)))}
        hits = []
        for chunk_id, score in ranked:
            chunk = rows.get(chunk_id)
            if chunk is None or chunk.version_id not in allowed:
                continue
            meta = allowed[chunk.version_id]
            hits.append(Hit(
                chunk_id=chunk.id, document_id=chunk.document_id, version_id=chunk.version_id,
                title=meta["title"], version=meta["version"], version_status=meta["status"],
                department=meta["department"], page_number=chunk.page_number, text=chunk.text,
                score=score, injection_score=chunk.injection_score,
                dense_score=dense.get(chunk_id, 0.0), sources=sources.get(chunk_id, []),
            ))
        return hits
