"""Original-file storage: local filesystem or any S3-compatible service (MinIO)."""

import shutil
from pathlib import Path
from typing import Protocol

from nexus_ai.core.config import Settings


class ObjectStorage(Protocol):
    def put(self, key: str, source: Path) -> None: ...
    def fetch(self, key: str, destination: Path) -> None: ...
    def delete(self, key: str) -> None: ...


class LocalStorage:
    def __init__(self, root: str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Storage key escapes the storage root")
        return path

    def put(self, key: str, source: Path) -> None:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(target)

    def fetch(self, key: str, destination: Path) -> None:
        shutil.copyfile(self._path(key), destination)

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


class MinioStorage:
    def __init__(self, settings: Settings):
        from minio import Minio

        self.bucket = settings.MINIO_BUCKET
        self.client = Minio(
            settings.MINIO_ENDPOINT,
            access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY,
            secure=settings.MINIO_SECURE,
        )
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def put(self, key: str, source: Path) -> None:
        self.client.fput_object(self.bucket, key, str(source))

    def fetch(self, key: str, destination: Path) -> None:
        self.client.fget_object(self.bucket, key, str(destination))

    def delete(self, key: str) -> None:
        self.client.remove_object(self.bucket, key)


def build_storage(settings: Settings) -> ObjectStorage:
    if settings.STORAGE_BACKEND == "minio":
        return MinioStorage(settings)
    return LocalStorage(settings.STORAGE_DIR)
