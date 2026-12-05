import pytest

from nexus_ai.core.config import get_settings
from nexus_ai.repositories.document_repository import DocumentRepository
from nexus_ai.services.versioning import VersioningService


class InMemoryStatusRepository:
    def __init__(self):
        self.statuses = {}

    def update_document_status(self, document_id, status):
        self.statuses[document_id] = status


@pytest.fixture
def repository(tmp_path, monkeypatch):
    monkeypatch.setattr(
        get_settings(),
        "METADATA_DIR",
        str(tmp_path),
    )
    return DocumentRepository()


@pytest.fixture
def service(repository):
    return VersioningService(
        repository,
        InMemoryStatusRepository(),
        InMemoryStatusRepository(),
    )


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
    repository.update(
        first_revision["document_id"],
        {"status": "indexed"},
    )
    service.activate_revision(first_revision["document_id"])

    second_revision = register_revision(service)
    repository.update(
        second_revision["document_id"],
        {"status": "indexed"},
    )
    activated = service.activate_revision(second_revision["document_id"])

    assert activated["status"] == "active"
    assert (
        repository.get(first_revision["document_id"])["status"]
        == "archived"
    )
    assert (
        repository.get(second_revision["document_id"])["status"]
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
    repository.update(
        revision["document_id"],
        {"status": "failed"},
    )

    with pytest.raises(ValueError, match="Cannot activate a failed document"):
        service.activate_revision(revision["document_id"])


def test_unindexed_revision_cannot_be_activated(service):
    revision = register_revision(service)

    with pytest.raises(ValueError, match="before it is indexed"):
        service.activate_revision(revision["document_id"])
