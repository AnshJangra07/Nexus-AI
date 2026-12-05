import json
from pathlib import Path

from nexus_ai.schemas.chunk import DocumentChunk


class ChunkRepository:

    def __init__(self):
        self.storage_dir = Path("storage/chunks")
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def save_chunks(
        self,
        document_id: str,
        chunks: list[DocumentChunk],
    ) -> None:

        destination = self.storage_dir / f"{document_id}.json"
        temporary = destination.with_suffix(".tmp")

        payload = [
            chunk.model_dump(mode="json")
            for chunk in chunks
        ]

        with temporary.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

        temporary.replace(destination)

    def get_chunks(self, document_id: str) -> list[dict]:

        path = self.storage_dir / f"{document_id}.json"

        if not path.exists():
            return []

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def get_all_chunks(self) -> list[dict]:
        """Load chunks across all indexed documents."""

        all_chunks = []

        for path in self.storage_dir.glob("*.json"):
            with path.open("r", encoding="utf-8") as file:
                document_chunks = json.load(file)

            all_chunks.extend(document_chunks)

        return all_chunks

    def update_document_status(
        self,
        document_id: str,
        status: str,
    ) -> None:
        path = self.storage_dir / f"{document_id}.json"

        if not path.exists():
            return

        with path.open("r", encoding="utf-8") as file:
            chunks = json.load(file)

        for chunk in chunks:
            chunk["status"] = status
            chunk.setdefault("metadata", {})["status"] = status

        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(chunks, file, indent=2)

        temporary.replace(path)