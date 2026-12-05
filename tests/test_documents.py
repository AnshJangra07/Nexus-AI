from fastapi.testclient import TestClient

from nexus_ai.core.config import get_settings
from nexus_ai.main import app

client = TestClient(app)


def test_upload_text_document(tmp_path, monkeypatch):
    settings = get_settings()

    monkeypatch.setattr(
        settings,
        "UPLOAD_DIR",
        str(tmp_path / "documents"),
    )

    monkeypatch.setattr(
        settings,
        "METADATA_DIR",
        str(tmp_path / "metadata"),
    )

    content = b"NEXUS AI document ingestion test."

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.txt",
                content,
                "text/plain",
            )
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["filename"] == "sample.txt"
    assert data["file_type"] == "txt"
    assert data["file_size"] == len(content)
    assert data["status"] == "uploaded"
    assert len(data["document_id"]) == 36
    assert len(data["logical_document_id"]) == 36
    assert data["version"] == 1
    assert len(data["sha256"]) == 64

    revision_response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"Updated NEXUS AI document ingestion test.",
                "text/plain",
            )
        },
        data={"logical_document_id": data["logical_document_id"]},
    )

    assert revision_response.status_code == 201
    assert (
        revision_response.json()["logical_document_id"]
        == data["logical_document_id"]
    )
    assert revision_response.json()["version"] == 2


def test_upload_unsupported_file():
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.exe",
                b"not allowed",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 415


def test_upload_empty_file():
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400