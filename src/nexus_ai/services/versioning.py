from uuid import uuid4


class VersioningService:
    def __init__(
        self,
        document_repository=None,
        chunk_repository=None,
        vector_repository=None,
    ):
        if document_repository is None:
            from nexus_ai.repositories.document_repository import (
                DocumentRepository,
            )

            document_repository = DocumentRepository()

        self.document_repository = document_repository
        self.chunk_repository = chunk_repository
        self.vector_repository = vector_repository

    def register_revision(
        self,
        logical_document_id: str,
        document_data: dict,
    ):
        existing = (
            self.document_repository
            .get_by_logical_id(logical_document_id)
        )

        next_version = max(
            (doc.get("version", 0) for doc in existing),
            default=0,
        ) + 1

        document = {
            **document_data,
            "document_id": document_data.get("document_id") or str(uuid4()),
            "logical_document_id": logical_document_id,
            "version": next_version,
            "status": "processing",
        }

        self.document_repository.save(document)
        return document

    def activate_revision(self, document_id: str):
        document = self.document_repository.get(document_id)

        if document is None:
            raise ValueError("Document not found")

        if document["status"] == "failed":
            raise ValueError(
                "Cannot activate a failed document"
            )

        if document["status"] not in {"indexed", "active"}:
            raise ValueError(
                "Cannot activate a document before it is indexed"
            )

        versions = self.document_repository.get_by_logical_id(
            document["logical_document_id"]
        )

        for version in versions:
            if (
                version["document_id"] != document_id
                and version["status"] == "active"
            ):
                self._set_revision_status(
                    version["document_id"],
                    "archived",
                )

        return self._set_revision_status(document_id, "active")

    def _set_revision_status(
        self,
        document_id: str,
        revision_status: str,
    ) -> dict:
        if self.chunk_repository is None:
            from nexus_ai.repositories.chunk_repository import (
                ChunkRepository,
            )

            self.chunk_repository = ChunkRepository()

        if self.vector_repository is None:
            from nexus_ai.services.dependencies import (
                get_vector_repository,
            )

            self.vector_repository = get_vector_repository()

        self.chunk_repository.update_document_status(
            document_id,
            revision_status,
        )
        self.vector_repository.update_document_status(
            document_id,
            revision_status,
        )
        return self.document_repository.update(
            document_id,
            {"status": revision_status},
        )