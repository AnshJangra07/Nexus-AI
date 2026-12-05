from uuid import uuid4


class VersioningService:
    def __init__(self, document_repository):
        self.document_repository = document_repository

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
            (doc["version"] for doc in existing),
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

        versions = self.document_repository.get_by_logical_id(
            document["logical_document_id"]
        )

        for version in versions:
            if (
                version["document_id"] != document_id
                and version["status"] == "active"
            ):
                self.document_repository.update(
                    version["document_id"],
                    {"status": "archived"},
                )

        return self.document_repository.update(
            document_id,
            {"status": "active"},
        )