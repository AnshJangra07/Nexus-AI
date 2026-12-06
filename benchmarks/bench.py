# ruff: noqa: S311
"""Micro-benchmark: ingestion throughput, search latency, answer latency (cold vs cached).

    uv run python benchmarks/bench.py --docs 200

Runs against a throw-away SQLite + in-memory Qdrant instance with the offline hash embedder,
so numbers reflect this codebase's own overhead, not an ML model or a network.
"""

import argparse
import io
import json
import random
import statistics
import tempfile
import time
from pathlib import Path

from sqlalchemy import select

from nexus_ai.container import build_container
from nexus_ai.core.config import Settings
from nexus_ai.db.models import User
from nexus_ai.security.principal import Principal
from nexus_ai.seed import seed

TOPICS = ["leave policy", "expense approval", "vendor onboarding", "incident response",
          "travel reimbursement", "data retention", "code review", "procurement"]
WORDS = ["policy", "employee", "approval", "manager", "limit", "budget", "quarter", "report", "review", "audit", "access", "request", "process", "document", "compliance", "security", "payment", "invoice", "contract"]


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * pct))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=200)
    parser.add_argument("--queries", type=int, default=100)
    args = parser.parse_args()
    rng = random.Random(7)

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            _env_file=None, APP_ENV="test", TOOLS_ENABLED=False, QDRANT_PATH=":memory:",
            DATABASE_URL=f"sqlite:///{tmp}/bench.db", STORAGE_DIR=f"{tmp}/objects",
            HR_DATA_FILE=f"{tmp}/hr.json", INLINE_WORKER=False)
        container = build_container(settings)
        seed(container, hr_file=f"{tmp}/hr.json")
        with container.db.session() as session:
            u = session.scalar(select(User).where(User.email == "admin@acme.example"))
            admin = Principal(u.id, u.org_id, u.email, u.full_name, u.role, u.department,
                              u.clearance)

        started = time.perf_counter()
        for i in range(args.docs):
            topic = TOPICS[i % len(TOPICS)]
            body = f"# {topic.title()} {i}\n\n" + "\n\n".join(
                f"Section {j}: " + " ".join(rng.choices(WORDS, k=60)) + f" Ref BENCH-{i:04d}-{j}."
                for j in range(6))
            with container.db.session() as session:
                container.documents.upload(
                    session, admin, io.BytesIO(body.encode()), f"bench_{i}.md",
                    title=f"Bench {topic} {i}", department="it", document_type="policy",
                    classification="internal", allowed_principals=["org"])
        container.worker.drain()
        ingest_seconds = time.perf_counter() - started

        queries = [f"{rng.choice(TOPICS)} {rng.choice(WORDS)} {rng.choice(WORDS)}"
                   for _ in range(args.queries)]
        latencies = []
        for q in queries:
            t = time.perf_counter()
            with container.db.session() as session:
                container.retrieval.search(session, admin, q, limit=5)
            latencies.append((time.perf_counter() - t) * 1000)

        question = "What is the approval limit for expense reports?"
        t = time.perf_counter()
        container.agent.answer(admin, question)
        cold_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        warm = container.agent.answer(admin, question)
        warm_ms = (time.perf_counter() - t) * 1000

        report = {
            "docs_ingested": args.docs,
            "ingest_docs_per_second": round(args.docs / ingest_seconds, 2),
            "search_ms": {"p50": round(statistics.median(latencies), 1),
                          "p95": round(percentile(latencies, 0.95), 1),
                          "queries": len(latencies)},
            "answer_ms": {"cold": round(cold_ms, 1), "cached": round(warm_ms, 1),
                          "cache_hit": warm.get("cache_hit") or warm.get("cache")},
            "note": "SQLite + in-memory Qdrant + hash embedder; not a production capacity figure",
        }
        container.close()
        print(json.dumps(report, indent=2))
        Path("benchmarks/last_run.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
