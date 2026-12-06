"""Idempotent ingestion: extract -> chunk -> screen -> embed -> index -> activate."""

import logging
import tempfile
from pathlib import Path

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from nexus_ai.core.config import Settings
from nexus_ai.db.models import (
    Chunk,
    ChunkEntity,
    Document,
    DocumentVersion,
    EmbeddingRecord,
    Organization,
    utcnow,
)
from nexus_ai.db.session import Database
from nexus_ai.ingestion.chunking import ChunkingService, TextChunk
from nexus_ai.ingestion.extractors import DocumentProcessor, ExtractionError
from nexus_ai.ingestion.storage import ObjectStorage
from nexus_ai.observability.metrics import SECURITY_EVENTS
from nexus_ai.observability.tracing import span
from nexus_ai.retrieval.embeddings import Embedder
from nexus_ai.retrieval.graph import extract_entities
from nexus_ai.retrieval.vector_store import VectorStore
from nexus_ai.security.guardrails import INJECTION_THRESHOLD, injection_score

logger = logging.getLogger(__name__)


def bump_corpus_epoch(session: Session, org_id: str) -> None:
    session.execute(
        update(Organization)
        .where(Organization.id == org_id)
        .values(corpus_epoch=Organization.corpus_epoch + 1)
    )


def activate(session: Session, vectors: VectorStore, version: DocumentVersion) -> None:
    """Make `version` the only active version of its document.

    Vector payloads are updated before the database commits. If anything fails midway the
    database (authoritative for authorization and status) still describes the old state.
    """
    siblings = session.scalars(
        select(DocumentVersion).where(
            DocumentVersion.document_id == version.document_id,
            DocumentVersion.status == "active",
            DocumentVersion.id != version.id,
        )
    ).all()
    vectors.set_version_status(version.id, "active")
    for sibling in siblings:
        vectors.set_version_status(sibling.id, "archived")
        sibling.status = "archived"
    version.status, version.activated_at = "active", utcnow()
    bump_corpus_epoch(session, version.org_id)


class IngestionPipeline:
    def __init__(self, settings: Settings, db: Database, storage: ObjectStorage,
                 vectors: VectorStore, embedder: Embedder):
        self.settings = settings
        self.db = db
        self.storage = storage
        self.vectors = vectors
        self.embedder = embedder
        self.processor = DocumentProcessor(settings)
        self.chunker = ChunkingService(settings.CHUNK_SIZE_TOKENS, settings.CHUNK_OVERLAP_TOKENS)

    def run(self, version_id: str) -> str:
        with self.db.session() as session:
            version = session.get(DocumentVersion, version_id)
            if version is None or version.status in ("active", "archived", "deleted", "indexed"):
                return "skipped"  # duplicate delivery of an already finished job
            version.status, version.error = "processing", None
            key, filename = version.storage_key, version.filename

        chunks = self._extract_and_chunk(version_id, key, Path(filename).suffix.lower())
        with span("ingestion.embed", chunks=len(chunks)):
            vectors, reused = self._embed(chunks)

        with self.db.session() as session:
            version = session.get(DocumentVersion, version_id)
            # Lock the document so concurrent versions activate in a consistent order.
            document = session.scalar(
                select(Document).where(Document.id == version.document_id).with_for_update()
            )
            if document.deleted_at is not None or version.status == "deleted":
                return "skipped"
            old = select(Chunk.id).where(Chunk.version_id == version_id)
            session.execute(delete(ChunkEntity).where(ChunkEntity.chunk_id.in_(old)))
            session.execute(delete(Chunk).where(Chunk.version_id == version_id))
            self.vectors.delete("version_id", version_id)

            flagged = 0
            points = []
            for chunk, vector in zip(chunks, vectors, strict=True):
                score = injection_score(chunk.text)
                flagged += score >= INJECTION_THRESHOLD
                session.add(Chunk(
                    id=chunk.chunk_id, org_id=version.org_id, document_id=document.id,
                    version_id=version_id, chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number, text=chunk.text,
                    token_count=chunk.token_count, content_hash=chunk.content_hash,
                    extraction_method=chunk.extraction_method, injection_score=score,
                ))
                points.append((chunk.chunk_id, vector, {
                    "org_id": version.org_id, "document_id": document.id,
                    "version_id": version_id, "status": "indexed",
                    "classification": document.classification,
                    "allow": document.allowed_principals,
                    "department": document.department,
                    "document_type": document.document_type,
                }))
            session.flush()
            for chunk in chunks:
                for entity in extract_entities(chunk.text):
                    session.add(ChunkEntity(chunk_id=chunk.chunk_id, entity=entity,
                                            org_id=version.org_id))
            with span("ingestion.index"):
                self.vectors.upsert(points)

            version.status = "indexed"
            version.chunk_count, version.reused_embeddings = len(chunks), reused
            version.flagged_chunks = flagged
            version.embedding_model = self.embedder.model_name
            if flagged:
                SECURITY_EVENTS.labels("injection_in_document").inc(flagged)
                logger.warning("version %s has %d instruction-like chunks", version_id, flagged)

            newer_active = session.scalar(
                select(DocumentVersion.id).where(
                    DocumentVersion.document_id == document.id,
                    DocumentVersion.status == "active",
                    DocumentVersion.version > version.version,
                )
            )
            if self.settings.AUTO_ACTIVATE and not newer_active:
                activate(session, self.vectors, version)
            return version.status

    def _extract_and_chunk(self, version_id: str, key: str, suffix: str) -> list[TextChunk]:
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / f"source{suffix}"
            self.storage.fetch(key, local)
            with span("ingestion.extract"):
                try:
                    extracted = self.processor.extract(str(local))
                except ExtractionError:
                    raise
                except Exception as exc:
                    raise ExtractionError(f"Could not parse file: {type(exc).__name__}") from exc
        chunks: list[TextChunk] = []
        for page in extracted.pages:
            chunks.extend(self.chunker.create_chunks(
                page.text, version_id, page.page_number, page.extraction_method,
                start_index=len(chunks),
            ))
        if not chunks:
            raise ExtractionError("No readable text was extracted from the document")
        return chunks

    def _embed(self, chunks: list[TextChunk]) -> tuple[list[list[float]], int]:
        """Embed only content that has never been embedded with this model."""
        model = self.embedder.model_name
        hashes = list({c.content_hash for c in chunks})
        with self.db.session() as session:
            known = {
                r.content_hash: r.vector
                for r in session.scalars(select(EmbeddingRecord).where(
                    EmbeddingRecord.model == model, EmbeddingRecord.content_hash.in_(hashes)
                ))
            }
        reused = sum(c.content_hash in known for c in chunks)
        missing = {c.content_hash: c.text for c in chunks if c.content_hash not in known}
        if missing:
            fresh = dict(zip(missing, self.embedder.embed_documents(list(missing.values())),
                             strict=True))
            with self.db.session() as session:
                for content_hash, vector in fresh.items():
                    session.merge(EmbeddingRecord(model=model, content_hash=content_hash,
                                                  vector=vector))
            known.update(fresh)
        return [known[c.content_hash] for c in chunks], reused
