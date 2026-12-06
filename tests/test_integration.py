"""Tests against real PostgreSQL and Redis. Skipped unless these are provided:

    NEXUS_TEST_POSTGRES_URL=postgresql+psycopg://user:pw@localhost:5432/nexus_test
    NEXUS_TEST_REDIS_URL=redis://localhost:6379/15
"""

import os
import threading
import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text

from nexus_ai.cache.backend import RedisCache, ResilientCache
from nexus_ai.db.models import Base, IngestionJob
from nexus_ai.main import create_app
from tests.helpers import LEAVE, Api

POSTGRES = os.environ.get("NEXUS_TEST_POSTGRES_URL")
REDIS = os.environ.get("NEXUS_TEST_REDIS_URL")
pytestmark = pytest.mark.integration


@pytest.fixture
def pg_container(make_container):
    if not POSTGRES:
        pytest.skip("NEXUS_TEST_POSTGRES_URL not set")
    container = make_container({"DATABASE_URL": POSTGRES})
    with container.db.engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    Base.metadata.create_all(container.db.engine)
    return container


def test_full_flow_on_postgres(pg_container):
    api = Api(TestClient(create_app(container=pg_container)), pg_container)
    admin = api.register()
    api.upload(admin, "leave.md", LEAVE, title="Leave Policy")
    result = api.ask(admin, "How many days of annual leave do employees get?")
    assert result["status"] == "answered" and "24 days" in result["answer"]
    assert api.get(admin, "/admin/audit/verify").json() == {"valid": True, "checked": 3, "broken_at": None} \
        or api.get(admin, "/admin/audit/verify").json()["valid"] is True


def test_concurrent_workers_never_claim_the_same_job(pg_container):
    api = Api(TestClient(create_app(container=pg_container)), pg_container)
    admin = api.register()
    for i in range(12):
        api.upload(admin, f"d{i}.md", f"{LEAVE} Variant {i} of the document.", drain=False)
    claimed: list[str] = []
    lock = threading.Lock()

    def run(worker: str):
        while (job := pg_container.queue.claim(worker)) is not None:
            with lock:
                claimed.append(job.id)
            time.sleep(0.01)
    threads = [threading.Thread(target=run, args=(f"w{i}",)) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(claimed) == 12 and len(set(claimed)) == 12  # each job exactly once
    with pg_container.db.session() as session:
        assert session.scalar(select(func.count()).select_from(IngestionJob)
                              .where(IngestionJob.status == "running")) == 12


def test_audit_chain_stays_valid_under_concurrent_writers(pg_container):
    from nexus_ai.db.models import Organization
    from nexus_ai.security import audit
    with pg_container.db.session() as session:
        session.add(Organization(id="org-1", name="o", slug="o"))

    def write(i: int):
        for j in range(5):
            with pg_container.db.session() as session:
                audit.record(session, "org-1", None, "test.event", f"{i}-{j}")
    threads = [threading.Thread(target=write, args=(i,)) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    with pg_container.db.session() as session:
        assert audit.verify_chain(session, "org-1") == {"valid": True, "checked": 20, "broken_at": None}


@pytest.mark.skipif(not REDIS, reason="NEXUS_TEST_REDIS_URL not set")
def test_redis_backend_and_end_to_end_cache(make_container):
    cache = RedisCache(REDIS)
    cache._client.flushdb()
    cache.set("k", "v", 5)
    assert cache.get("k") == "v" and [cache.incr("n", 5) for _ in range(3)] == [1, 2, 3]
    container = make_container({"REDIS_URL": REDIS})
    api = Api(TestClient(create_app(container=container)), container)
    admin = api.register()
    api.upload(admin, "leave.md", LEAVE)
    q = "How many days of annual leave do employees get?"
    assert api.ask(admin, q)["cache_hit"] is None and api.ask(admin, q)["cache_hit"] == "exact"
    assert container.backend.name == "redis"


def test_unreachable_redis_degrades_gracefully(make_container):
    container = make_container({"REDIS_URL": "redis://127.0.0.1:1/0"})
    assert isinstance(container.backend, ResilientCache)
    api = Api(TestClient(create_app(container=container)), container)
    admin = api.register()
    api.upload(admin, "leave.md", LEAVE)
    q = "How many days of annual leave do employees get?"
    first, second = api.ask(admin, q), api.ask(admin, q)
    assert first["status"] == second["status"] == "answered" and second["cache_hit"] is None
    ready = api.client.get("/health/ready")
    assert ready.status_code == 200 and ready.json()["checks"]["cache"] == "down"
