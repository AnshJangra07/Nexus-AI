import pytest
from fastapi.testclient import TestClient

from nexus_ai.container import Container, build_container
from nexus_ai.core.config import Settings
from nexus_ai.main import create_app
from tests.helpers import Api


@pytest.fixture
def make_settings(tmp_path):
    def build(**overrides) -> Settings:
        values = dict(
            APP_ENV="test", TOOLS_ENABLED=False, DATABASE_URL=f"sqlite:///{tmp_path}/test.db",
            STORAGE_DIR=str(tmp_path / "objects"), QDRANT_PATH=":memory:", INLINE_WORKER=False,
            JWT_SECRET="t" * 40, EMBEDDING_PROVIDER="hash", RERANKER_PROVIDER="lexical",
            API_REQUESTS_PER_MINUTE=10_000, LOGIN_ATTEMPTS_PER_MINUTE=1000,
            JOB_BACKOFF_SECONDS=0.0, WEB_DIST="/nonexistent",
        )
        values.update(overrides)
        return Settings(_env_file=None, **values)
    return build


@pytest.fixture
def make_container(make_settings):
    created: list[Container] = []

    def build(settings_overrides: dict | None = None, **kwargs) -> Container:
        container = build_container(make_settings(**(settings_overrides or {})), **kwargs)
        created.append(container)
        return container
    yield build
    for container in created:
        container.close()


@pytest.fixture
def container(make_container) -> Container:
    return make_container()


@pytest.fixture
def api(container) -> Api:
    return Api(TestClient(create_app(container=container)), container)
