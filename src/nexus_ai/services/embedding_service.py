
import torch
from sentence_transformers import SentenceTransformer

from nexus_ai.core.config import get_settings


class EmbeddingService:
    """Generate local text embeddings."""

    def __init__(self):
        settings = get_settings()

        if settings.EMBEDDING_DEVICE == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = settings.EMBEDDING_DEVICE

        self.model = SentenceTransformer(
            settings.EMBEDDING_MODEL,
            device=device,
        )

        self.batch_size = settings.EMBEDDING_BATCH_SIZE

        self.model_name_value = settings.EMBEDDING_MODEL

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    @property
    def model_name(self) -> str:
        return self.model_name_value