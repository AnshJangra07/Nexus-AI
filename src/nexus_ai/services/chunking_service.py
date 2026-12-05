
import hashlib
import re
from uuid import NAMESPACE_URL, uuid5

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from nexus_ai.schemas.chunk import DocumentChunk


class ChunkingService:

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        min_chunk_chars: int = 100,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be >= 0 and smaller than chunk_size"
            )

        self.min_chunk_chars = min_chunk_chars

        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                "; ",
                ", ",
                " ",
                "",
            ],
            keep_separator=True,
        )

    @staticmethod
    def normalize_text(text: str) -> str:
        text = text.replace("\x00", " ")
        text = text.replace("\r\n", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def create_chunks(
        self,
        text: str,
        document_id: str,
        metadata: dict | None = None,
    ) -> list[DocumentChunk]:

        if not text or not text.strip():
            return []

        normalized_text = self.normalize_text(text)

        if not normalized_text:
            return []

        raw_chunks = self.splitter.split_text(normalized_text)
        metadata = metadata or {}
        logical_document_id = metadata.get(
            "logical_document_id",
            document_id,
        )
        version = metadata.get("version", 1)
        page_number = metadata.get("page_number")
        extraction_method = metadata.get("extraction_method")

        chunks = []

        for index, chunk_text in enumerate(raw_chunks):
            chunk_text = chunk_text.strip()

            if len(chunk_text) < self.min_chunk_chars:
                continue

            token_count = len(
                self.tokenizer.encode(chunk_text)
            )

            identity = (
                f"{logical_document_id}:{version}:{page_number}:{index}:"
                f"{hashlib.sha256(chunk_text.encode()).hexdigest()}"
            )

            chunk_id = str(
                uuid5(NAMESPACE_URL, identity)
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    logical_document_id=logical_document_id,
                    version=version,
                    extraction_method=extraction_method,
                    chunk_index=index,
                    text=chunk_text,
                    token_count=token_count,
                    page_number=page_number,
                    metadata=metadata or {},
                )
            )

        return chunks