import json
import os
from pathlib import Path
from typing import Any

from nexus_ai.core.config import get_settings


class DocumentRepository:
    """Development metadata repository using JSON files."""

    def __init__(self) -> None:
        settings = get_settings()
        self.metadata_dir = Path(settings.METADATA_DIR)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def save(self, document: dict[str, Any]) -> None:
        document_id = document["document_id"]

        destination = self.metadata_dir / f"{document_id}.json"
        temporary = self.metadata_dir / f"{document_id}.tmp"

        with temporary.open("w", encoding="utf-8") as file:
            json.dump(document, file, indent=2, default=str)

        os.replace(temporary, destination)

    
    def get(self, document_id: str) -> dict | None:
        source = self.metadata_dir / f"{document_id}.json"

        if not source.exists():
            return None

        with source.open("r", encoding="utf-8") as file:
            return json.load(file)

    def get_by_logical_id(self, logical_document_id: str) -> list[dict]:
        documents = []

        for source in self.metadata_dir.glob("*.json"):
            with source.open("r", encoding="utf-8") as file:
                document = json.load(file)

            if document.get("logical_document_id") == logical_document_id:
                documents.append(document)

        return documents

    def update(self, document_id: str, updates: dict) -> dict:
        document = self.get(document_id)

        if document is None:
            raise FileNotFoundError(
                f"Document not found: {document_id}"
            )

        document.update(updates)
        self.save(document)

        return document
