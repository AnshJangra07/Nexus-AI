"""Document management: upload, versioning, access control, deletion."""

import hashlib
import re
import tempfile
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from nexus_ai.core.config import Settings
from nexus_ai.core.errors import (
    Conflict,
    NotFound,
    PayloadTooLarge,
    PermissionDenied,
    Unprocessable,
    UnsupportedMedia,
)
from nexus_ai.db.models import (
    Chunk,
    ChunkEntity,
    Document,
    DocumentVersion,
    IngestionJob,
    new_id,
    utcnow,
)
from nexus_ai.ingestion.extractors import SUPPORTED_EXTENSIONS
from nexus_ai.ingestion.pipeline import activate, bump_corpus_epoch
from nexus_ai.ingestion.storage import ObjectStorage
from nexus_ai.retrieval.vector_store import VectorStore
from nexus_ai.security import audit
from nexus_ai.security.principal import CLASSIFICATIONS, ROLES, Principal

_PRINCIPAL = re.compile(r"^(org|dept:[a-z0-9_-]{{1,40}}|role:({})|user:[0-9a-f-]{{36}})$".format("|".join(ROLES)))


def validate_acl(allowed: list[str] | None) -> list[str]:
    allowed = sorted(set(allowed or ["org"]))
    if bad := [a for a in allowed if not _PRINCIPAL.match(a)]:
        raise Unprocessable(f"Invalid access entries: {', '.join(bad[:5])}")
    return allowed


class DocumentService:
    def __init__(self, settings: Settings, storage: ObjectStorage, vectors: VectorStore):
        self.settings = settings
        self.storage = storage
        self.vectors = vectors

    # ---- reads ---------------------------------------------------------------------
    def get(self, session: Session, principal: Principal, document_id: str) -> Document:
        document = session.get(Document, document_id)
        if (
            document is None
            or document.deleted_at is not None
            or not principal.can_read(document.org_id, document.classification,
                                      document.allowed_principals)
        ):
            # Identical answer for "missing" and "not yours": existence is not disclosed.
            raise NotFound("Document not found")
        return document

    def _manageable(self, session: Session, principal: Principal, document_id: str) -> Document:
        document = self.get(session, principal, document_id)
        if not principal.can_manage(document.org_id, document.department,
                                    document.classification, document.allowed_principals):
            raise PermissionDenied("You may not modify this document")
        return document

    def list_documents(self, session: Session, principal: Principal) -> "list[dict]":
        documents = session.scalars(
            select(Document)
            .where(Document.org_id == principal.org_id, Document.deleted_at.is_(None))
            .order_by(Document.created_at.desc())
        )
        return [
            self.describe(session, d)
            for d in documents
            if principal.can_read(d.org_id, d.classification, d.allowed_principals)
        ]

    def describe(self, session: Session, document: Document) -> dict:
        versions = session.scalars(
            select(DocumentVersion)
            .where(DocumentVersion.document_id == document.id)
            .order_by(DocumentVersion.version.desc())
        )
        return {
            "id": document.id,
            "title": document.title,
            "department": document.department,
            "document_type": document.document_type,
            "classification": CLASSIFICATIONS[document.classification],
            "allowed_principals": document.allowed_principals,
            "versions": [
                {
                    "id": v.id, "version": v.version, "status": v.status, "filename": v.filename,
                    "chunk_count": v.chunk_count, "reused_embeddings": v.reused_embeddings,
                    "flagged_chunks": v.flagged_chunks, "error": v.error,
                }
                for v in versions
            ],
        }

    # ---- writes --------------------------------------------------------------------
    def upload(
        self,
        session: Session,
        principal: Principal,
        stream: BinaryIO,
        filename: str,
        *,
        document_id: str | None = None,
        title: str | None = None,
        department: str | None = None,
        document_type: str = "general",
        classification: str = "internal",
        allowed_principals: list[str] | None = None,
    ) -> dict:
        principal.require("documents:write")
        filename = Path(filename.replace("\\", "/")).name[-200:]
        extension = Path(filename).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise UnsupportedMedia("Unsupported document format")

        if document_id:
            document = self._manageable(session, principal, document_id)
            session.execute(
                select(Document.id).where(Document.id == document.id).with_for_update()
            )
        else:
            if classification not in CLASSIFICATIONS:
                raise Unprocessable(f"classification must be one of {CLASSIFICATIONS}")
            level = CLASSIFICATIONS.index(classification)
            department = (department or principal.department).strip().lower()
            allowed = validate_acl(allowed_principals)
            if not principal.can_manage(principal.org_id, department, level, allowed):
                raise PermissionDenied(
                    "You can only publish within your department and clearance, "
                    "to an audience that includes you"
                )
            document = Document(
                id=new_id(), org_id=principal.org_id, owner_id=principal.user_id,
                title=(title or Path(filename).stem).strip()[:200], department=department,
                document_type=document_type.strip().lower()[:40] or "general",
                classification=level, allowed_principals=allowed,
            )

        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / f"upload{extension}"
            size, sha256 = self._spool(stream, local, extension)

            latest = session.scalar(
                select(DocumentVersion)
                .where(DocumentVersion.document_id == document.id)
                .order_by(DocumentVersion.version.desc())
                .limit(1)
            )
            if latest and latest.sha256 == sha256 and latest.status != "failed":
                return {"document_id": document.id, "version_id": latest.id,
                        "version": latest.version, "status": latest.status, "duplicate": True}

            number = (latest.version if latest else 0) + 1
            version_id = new_id()
            key = f"{principal.org_id}/{document.id}/{version_id}{extension}"
            self.storage.put(key, local)

        if not document_id:
            session.add(document)
            session.flush()
        session.add(DocumentVersion(
            id=version_id, org_id=principal.org_id, document_id=document.id, version=number,
            filename=filename, file_type=extension[1:], file_size=size, sha256=sha256,
            storage_key=key, created_by=principal.user_id,
        ))
        session.flush()
        session.add(IngestionJob(
            org_id=principal.org_id, version_id=version_id,
            idempotency_key=f"index:{version_id}", max_attempts=self.settings.JOB_MAX_ATTEMPTS,
        ))
        audit.record(session, principal.org_id, principal.user_id, "document.upload",
                     document.id, detail={"version": number, "sha256": sha256})
        return {"document_id": document.id, "version_id": version_id, "version": number,
                "status": "queued", "duplicate": False}

    def _spool(self, stream: BinaryIO, target: Path, extension: str) -> tuple[int, str]:
        limit = self.settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        size, digest, head = 0, hashlib.sha256(), b""
        with target.open("wb") as output:
            while block := stream.read(1024 * 1024):
                size += len(block)
                if size > limit:
                    raise PayloadTooLarge("File exceeds the maximum upload size")
                head = head or block[:16]
                digest.update(block)
                output.write(block)
        if not size:
            raise Unprocessable("Empty files are not allowed")
        if extension == ".pdf" and not head.startswith(b"%PDF-"):
            raise UnsupportedMedia("Invalid PDF file signature")
        if extension == ".docx" and not head.startswith(b"PK"):
            raise UnsupportedMedia("Invalid DOCX file signature")
        return size, digest.hexdigest()

    def activate_version(self, session: Session, principal: Principal, document_id: str,
                         version_id: str) -> dict:
        document = self._manageable(session, principal, document_id)
        session.execute(select(Document.id).where(Document.id == document.id).with_for_update())
        version = session.get(DocumentVersion, version_id)
        if version is None or version.document_id != document.id:
            raise NotFound("Version not found")
        if version.status not in ("indexed", "archived", "active"):
            raise Conflict(f"Cannot activate a version in state '{version.status}'")
        activate(session, self.vectors, version)
        audit.record(session, principal.org_id, principal.user_id, "document.activate",
                     document.id, detail={"version": version.version})
        return self.describe(session, document)

    def set_access(self, session: Session, principal: Principal, document_id: str,
                   classification: str, allowed_principals: list[str]) -> dict:
        document = self._manageable(session, principal, document_id)
        if classification not in CLASSIFICATIONS:
            raise Unprocessable(f"classification must be one of {CLASSIFICATIONS}")
        level, allowed = CLASSIFICATIONS.index(classification), validate_acl(allowed_principals)
        if not principal.can_manage(document.org_id, document.department, level, allowed):
            raise PermissionDenied("The new access rule would exceed your authority")
        document.classification, document.allowed_principals = level, allowed
        bump_corpus_epoch(session, document.org_id)
        audit.record(session, principal.org_id, principal.user_id, "document.access_change",
                     document.id, detail={"classification": classification, "allowed": allowed})
        # Retrieval re-checks the database, so a failure here cannot widen access.
        self.vectors.set_document_access(document.id, level, allowed)
        return self.describe(session, document)

    def delete(self, session: Session, principal: Principal, document_id: str) -> None:
        document = self._manageable(session, principal, document_id)
        versions = session.scalars(
            select(DocumentVersion).where(DocumentVersion.document_id == document.id)
        ).all()
        keys = [v.storage_key for v in versions]
        chunk_ids = select(Chunk.id).where(Chunk.document_id == document.id)
        session.execute(delete(ChunkEntity).where(ChunkEntity.chunk_id.in_(chunk_ids)))
        session.execute(delete(Chunk).where(Chunk.document_id == document.id))
        for version in versions:
            version.status = "deleted"
        document.deleted_at = utcnow()
        bump_corpus_epoch(session, document.org_id)
        audit.record(session, principal.org_id, principal.user_id, "document.delete", document.id)
        # Content is already unreachable; index and file cleanup follow.
        self.vectors.delete("document_id", document.id)
        for key in keys:
            self.storage.delete(key)
