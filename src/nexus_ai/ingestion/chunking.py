"""Token-aware recursive chunking with deterministic chunk ids."""

import hashlib
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from uuid import NAMESPACE_URL, uuid5

from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


@lru_cache
def _tiktoken():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:  # the encoding file is downloaded on first use
        logger.warning("tiktoken unavailable (%s); using approximate token counts",
                       type(exc).__name__)
        return None


def count_tokens(text: str) -> int:
    encoder = _tiktoken()
    if encoder is not None:
        return len(encoder.encode(text, disallowed_special=()))
    # Offline approximation: one token per short word piece or punctuation mark.
    return len(re.findall(r"\w{1,6}|[^\w\s]", text))


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    chunk_index: int
    text: str
    token_count: int
    content_hash: str
    page_number: int | None
    extraction_method: str


class ChunkingService:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 60, min_chunk_chars: int = 20):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.min_chunk_chars = min_chunk_chars
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=count_tokens,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            keep_separator="end",
        )

    @staticmethod
    def normalize_text(text: str) -> str:
        text = text.replace("\x00", " ").replace("\r\n", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    def create_chunks(
        self,
        text: str,
        version_id: str,
        page_number: int | None = None,
        extraction_method: str = "native",
        start_index: int = 0,
    ) -> list[TextChunk]:
        normalized = self.normalize_text(text or "")
        if not normalized:
            return []
        pieces = [p.strip() for p in self.splitter.split_text(normalized)]
        # Tiny fragments are noise, unless the whole page is tiny.
        kept = [p for p in pieces if len(p) >= self.min_chunk_chars] or [p for p in pieces if p]
        chunks = []
        for offset, piece in enumerate(kept):
            index = start_index + offset
            content_hash = hashlib.sha256(piece.encode()).hexdigest()
            identity = f"{version_id}:{page_number}:{index}:{content_hash}"
            chunks.append(
                TextChunk(
                    chunk_id=str(uuid5(NAMESPACE_URL, identity)),
                    chunk_index=index,
                    text=piece,
                    token_count=count_tokens(piece),
                    content_hash=content_hash,
                    page_number=page_number,
                    extraction_method=extraction_method,
                )
            )
        return chunks
