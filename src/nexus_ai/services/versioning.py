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

        document_data["logical_document_id"] = (
            logical_document_id
        )

        document_data["version"] = next_version
        document_data["status"] = "processing"

        return self.document_repository.create(
            document_data
        )

    def activate_revision(self, document_id: str):
        document = (
            self.document_repository.get_by_id(document_id)
        )

        if document is None:
            raise ValueError("Document not found")

        if document["status"] == "failed":
            raise ValueError(
                "Cannot activate a failed document"
            )

        versions = (
            self.document_repository.get_by_logical_id(
                document["logical_document_id"]
            )
        )

        for version in versions:
            if version["status"] == "active":
                version["status"] = "archived"
                self.document_repository.update(version)

        document["status"] = "active"

        return self.document_repository.update(document)