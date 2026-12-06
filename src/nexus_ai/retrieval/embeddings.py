"""Embedding providers behind one interface."""

import hashlib
import itertools
import math
from typing import Protocol

from nexus_ai.core.config import Settings
from nexus_ai.core.text import terms


class Embedder(Protocol):
    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Deterministic feature-hashing embedder.

    It needs no model download, so tests, CI and offline demos work anywhere. It captures
    word overlap, NOT meaning: use `sentence-transformers` for real semantic search.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.model_name = f"hash-{dimension}"

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        words = terms(text)
        features = words + [f"{a}_{b}" for a, b in itertools.pairwise(words)]
        for feature in features:
            raw = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(raw[:4], "big") % self.dimension
            vector[index] += 1.0 if raw[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if not norm:
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str, batch_size: int):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the ML extra: uv sync --extra ml") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name
        self.batch_size = batch_size
        self.dimension = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self.model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embedder(settings: Settings) -> Embedder:
    if settings.EMBEDDING_PROVIDER == "sentence-transformers":
        return SentenceTransformerEmbedder(
            settings.EMBEDDING_MODEL, settings.EMBEDDING_DEVICE, settings.EMBEDDING_BATCH_SIZE
        )
    return HashEmbedder(settings.HASH_EMBEDDING_DIM)
