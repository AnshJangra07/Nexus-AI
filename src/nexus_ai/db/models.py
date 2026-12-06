"""Relational schema. PostgreSQL in production, SQLite for local development and tests.

Every tenant-owned row carries `org_id`; every query in the application filters on it.
"""

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def new_id() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


def pk() -> Mapped[str]:
    return mapped_column(String(36), primary_key=True, default=new_id)


def org_fk() -> Mapped[str]:
    return mapped_column(ForeignKey("organizations.id"), index=True)


def timestamp() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), default=utcnow)


def optional_timestamp() -> Mapped[datetime | None]:
    return mapped_column(DateTime(timezone=True), nullable=True)


class Organization(Base):
    __tablename__ = "organizations"
    id: Mapped[str] = pk()
    name: Mapped[str] = mapped_column(String(120))
    slug: Mapped[str] = mapped_column(String(80), unique=True)
    # Epochs are part of every cache key: bumping one invalidates all dependent entries.
    corpus_epoch: Mapped[int] = mapped_column(Integer, default=0)
    acl_epoch: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = timestamp()


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = pk()
    org_id: Mapped[str] = org_fk()
    email: Mapped[str] = mapped_column(String(254), unique=True)
    full_name: Mapped[str] = mapped_column(String(120))
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="employee")
    department: Mapped[str] = mapped_column(String(40), default="general")
    clearance: Mapped[int] = mapped_column(Integer, default=1)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    token_version: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = timestamp()


class Document(Base):
    """A logical document; its content lives in immutable versions."""

    __tablename__ = "documents"
    id: Mapped[str] = pk()
    org_id: Mapped[str] = org_fk()
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    title: Mapped[str] = mapped_column(String(200))
    department: Mapped[str] = mapped_column(String(40), default="general")
    document_type: Mapped[str] = mapped_column(String(40), default="general")
    classification: Mapped[int] = mapped_column(Integer, default=1)
    allowed_principals: Mapped[list] = mapped_column(JSON, default=lambda: ["org"])
    created_at: Mapped[datetime] = timestamp()
    deleted_at: Mapped[datetime | None] = optional_timestamp()


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (UniqueConstraint("document_id", "version"),)
    id: Mapped[str] = pk()
    org_id: Mapped[str] = org_fk()
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    filename: Mapped[str] = mapped_column(String(255))
    file_type: Mapped[str] = mapped_column(String(10))
    file_size: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    storage_key: Mapped[str] = mapped_column(String(400))
    # queued -> processing -> indexed -> active -> archived | failed | deleted
    status: Mapped[str] = mapped_column(String(20), default="queued")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    reused_embeddings: Mapped[int] = mapped_column(Integer, default=0)
    flagged_chunks: Mapped[int] = mapped_column(Integer, default=0)
    embedding_model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_by: Mapped[str] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = timestamp()
    activated_at: Mapped[datetime | None] = optional_timestamp()


class Chunk(Base):
    __tablename__ = "chunks"
    id: Mapped[str] = pk()
    org_id: Mapped[str] = org_fk()
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    version_id: Mapped[str] = mapped_column(ForeignKey("document_versions.id"), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    extraction_method: Mapped[str] = mapped_column(String(20), default="native")
    injection_score: Mapped[float] = mapped_column(Float, default=0.0)


class ChunkEntity(Base):
    """Edges of the lightweight entity graph used for multi-hop expansion."""

    __tablename__ = "chunk_entities"
    __table_args__ = (Index("ix_entity_lookup", "org_id", "entity"),)
    chunk_id: Mapped[str] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True
    )
    entity: Mapped[str] = mapped_column(String(80), primary_key=True)
    org_id: Mapped[str] = org_fk()


class EmbeddingRecord(Base):
    """Durable embedding cache: unchanged chunks are never re-embedded."""

    __tablename__ = "embedding_cache"
    model: Mapped[str] = mapped_column(String(200), primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    vector: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = timestamp()


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (Index("ix_jobs_claim", "status", "run_after"),)
    id: Mapped[str] = pk()
    org_id: Mapped[str] = org_fk()
    version_id: Mapped[str] = mapped_column(ForeignKey("document_versions.id"), index=True)
    idempotency_key: Mapped[str] = mapped_column(String(120), unique=True)
    # queued -> running -> succeeded | queued (retry) | dead
    status: Mapped[str] = mapped_column(String(20), default="queued")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    run_after: Mapped[datetime] = timestamp()
    locked_at: Mapped[datetime | None] = optional_timestamp()
    locked_by: Mapped[str | None] = mapped_column(String(80), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = timestamp()
    finished_at: Mapped[datetime | None] = optional_timestamp()


class QueryRun(Base):
    __tablename__ = "query_runs"
    id: Mapped[str] = pk()
    org_id: Mapped[str] = org_fk()
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(30))
    mode: Mapped[str] = mapped_column(String(30))
    cache_hit: Mapped[str | None] = mapped_column(String(20), nullable=True)
    citations: Mapped[list] = mapped_column(JSON, default=list)
    trace: Mapped[list] = mapped_column(JSON, default=list)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = timestamp()


class LLMCall(Base):
    __tablename__ = "llm_calls"
    id: Mapped[str] = pk()
    org_id: Mapped[str] = mapped_column(String(36), index=True)
    request_id: Mapped[str] = mapped_column(String(64))
    task: Mapped[str] = mapped_column(String(20))
    provider: Mapped[str] = mapped_column(String(30))
    model: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(20))
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(String(300), nullable=True)
    created_at: Mapped[datetime] = timestamp()


class ApprovalRequest(Base):
    __tablename__ = "approval_requests"
    id: Mapped[str] = pk()
    org_id: Mapped[str] = org_fk()
    requester_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    tool: Mapped[str] = mapped_column(String(120))
    arguments: Mapped[dict] = mapped_column(JSON)
    # pending -> approved -> executed | failed; pending -> rejected
    status: Mapped[str] = mapped_column(String(20), default="pending")
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    decided_by: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = timestamp()
    decided_at: Mapped[datetime | None] = optional_timestamp()


class AuditEvent(Base):
    """Append-only, hash-chained per organization (tamper evident)."""

    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    org_id: Mapped[str] = org_fk()
    actor_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    action: Mapped[str] = mapped_column(String(60))
    resource: Mapped[str] = mapped_column(String(120), default="")
    outcome: Mapped[str] = mapped_column(String(20), default="success")
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    request_id: Mapped[str] = mapped_column(String(64), default="-")
    created_at: Mapped[str] = mapped_column(String(40))
    prev_hash: Mapped[str] = mapped_column(String(64))
    hash: Mapped[str] = mapped_column(String(64))
