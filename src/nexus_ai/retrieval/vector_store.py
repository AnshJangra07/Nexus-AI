"""Qdrant adapter. Authorization is part of the query itself (pre-filtering)."""

import threading
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models

from nexus_ai.core.config import Settings
from nexus_ai.security.principal import Principal

KEYWORD_FIELDS = ("org_id", "document_id", "version_id", "status", "allow", "department",
                  "document_type")


@dataclass(frozen=True)
class SearchScope:
    principal: Principal
    statuses: tuple[str, ...] = ("active",)
    department: str | None = None
    document_type: str | None = None
    document_id: str | None = None
    version_id: str | None = None


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _any(key: str, values) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchAny(any=sorted(values)))


def build_filter(scope: SearchScope) -> models.Filter:
    principal = scope.principal
    must = [
        _match("org_id", principal.org_id),
        _any("status", scope.statuses),
        models.FieldCondition(key="classification", range=models.Range(lte=principal.clearance)),
    ]
    if not principal.is_admin:
        must.append(_any("allow", principal.grants()))
    for key in ("department", "document_type", "document_id", "version_id"):
        if value := getattr(scope, key):
            must.append(_match(key, value))
    return models.Filter(must=must)


class VectorStore:
    def __init__(self, settings: Settings, dimension: int):
        self.collection = settings.QDRANT_COLLECTION
        self.remote = bool(settings.QDRANT_URL)
        if self.remote:
            self.client = QdrantClient(
                url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY or None,
                timeout=settings.QDRANT_TIMEOUT_SECONDS,
            )
        elif settings.QDRANT_PATH in ("", ":memory:"):
            self.client = QdrantClient(location=":memory:")
        else:
            Path(settings.QDRANT_PATH).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=settings.QDRANT_PATH)
        # The embedded client is not thread safe.
        self._lock = nullcontext() if self.remote else threading.RLock()
        self.dimension = dimension
        self._ready = False

    def ensure_collection(self) -> None:
        if self._ready:
            return
        with self._lock:
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(
                        size=self.dimension, distance=models.Distance.COSINE
                    ),
                )
                if self.remote:
                    for name in KEYWORD_FIELDS:
                        self.client.create_payload_index(
                            self.collection, name, models.PayloadSchemaType.KEYWORD
                        )
                    self.client.create_payload_index(
                        self.collection, "classification", models.PayloadSchemaType.INTEGER
                    )
            else:
                size = self.client.get_collection(self.collection).config.params.vectors.size
                if size != self.dimension:
                    raise RuntimeError(
                        f"Collection {self.collection} has dimension {size}, embedder produces "
                        f"{self.dimension}. Use a new QDRANT_COLLECTION and re-ingest the documents."
                    )
            self._ready = True

    def upsert(self, points: list[tuple[str, list[float], dict]]) -> None:
        self.ensure_collection()
        with self._lock:
            for start in range(0, len(points), 256):
                self.client.upsert(
                    self.collection,
                    points=[models.PointStruct(id=i, vector=v, payload=p)
                            for i, v, p in points[start:start + 256]],
                    wait=True,
                )

    def _set_payload(self, key: str, value: str, payload: dict) -> None:
        self.ensure_collection()
        with self._lock:
            self.client.set_payload(
                self.collection, payload=payload,
                points=models.Filter(must=[_match(key, value)]), wait=True,
            )

    def set_version_status(self, version_id: str, status: str) -> None:
        self._set_payload("version_id", version_id, {"status": status})

    def set_document_access(self, document_id: str, classification: int, allow: list[str]) -> None:
        self._set_payload("document_id", document_id,
                          {"classification": classification, "allow": allow})

    def delete(self, key: str, value: str) -> None:
        self.ensure_collection()
        with self._lock:
            self.client.delete(
                self.collection,
                points_selector=models.FilterSelector(filter=models.Filter(must=[_match(key, value)])),
                wait=True,
            )

    def search(self, vector: list[float], scope: SearchScope, limit: int) -> list[tuple[str, float]]:
        self.ensure_collection()
        with self._lock:
            points = self.client.query_points(
                self.collection, query=vector, query_filter=build_filter(scope),
                limit=limit, with_payload=False,
            ).points
        return [(str(p.id), float(p.score)) for p in points]

    def ping(self) -> bool:
        with self._lock:
            self.client.get_collections()
        return True

    def close(self) -> None:
        self.client.close()
