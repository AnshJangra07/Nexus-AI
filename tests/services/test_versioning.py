import pytest

from nexus_ai.services.versioning import VersioningService


class InMemoryDocumentRepository:
    def __init__(self):
        self.documents = {}
        self.next_id = 1

    def get_by_logical_id(self, logical_document_id):
        return [
            document
            for document in self.documents.values()
            if document["logical_document_id"] == logical_document_id
        ]

    def create(self, document_data):
        document_id = f"document-{self.next_id}"
        self.next_id += 1
        document = {
            **document_data,
            "document_id": document_id,
        }
        self.documents[document_id] = document
        return document

    def get_by_id(self, document_id):
        return self.documents.get(document_id)

    def update(self, document):
        self.documents[document["document_id"]] = document
        return document


@pytest.fixture
def repository():
    return InMemoryDocumentRepository()


@pytest.fixture
def service(repository):
    return VersioningService(repository)


def register_revision(service, logical_document_id="policy-1"):
    return service.register_revision(
        logical_document_id,
        {"filename": "policy.pdf"},
    )


def test_first_revision_is_version_one(service):
    revision = register_revision(service)

    assert revision["version"] == 1


def test_second_revision_is_version_two(service):
    register_revision(service)

    revision = register_revision(service)

    assert revision["version"] == 2


def test_third_revision_is_version_three(service):
    register_revision(service)
    register_revision(service)

    revision = register_revision(service)

    assert revision["version"] == 3


def test_registered_revision_starts_in_processing(service):
    revision = register_revision(service)

    assert revision["status"] == "processing"


def test_activation_archives_previous_version(
    service,
    repository,
):
    first_revision = register_revision(service)
    service.activate_revision(first_revision["document_id"])

    second_revision = register_revision(service)
    activated = service.activate_revision(second_revision["document_id"])

    assert activated["status"] == "active"
    assert (
        repository.get_by_id(first_revision["document_id"])["status"]
        == "archived"
    )
    assert (
        repository.get_by_id(second_revision["document_id"])["status"]
        == "active"
    )


def test_unknown_document_id_raises_error(service):
    with pytest.raises(ValueError, match="Document not found"):
        service.activate_revision("unknown-document")


def test_failed_revision_cannot_be_activated(
    service,
    repository,
):
    revision = register_revision(service)
    revision["status"] = "failed"
    repository.update(revision)

    with pytest.raises(ValueError, match="Cannot activate a failed document"):
        service.activate_revision(revision["document_id"])
