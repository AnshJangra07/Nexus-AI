"""`nexus` command line: serve, worker, gateway, init-db, seed, eval."""

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nexus", description="NEXUS AI")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("worker", help="run an ingestion worker")
    gateway = sub.add_parser("gateway", help="run the LLM gateway service")
    gateway.add_argument("--host", default="127.0.0.1")
    gateway.add_argument("--port", type=int, default=8100)
    sub.add_parser("init-db", help="create tables (development; use alembic in production)")
    sub.add_parser("seed", help="load the demo organization and sample documents")
    evaluate = sub.add_parser("eval", help="run the golden-set evaluation")
    evaluate.add_argument("--dataset", default="data/golden/acme.json")
    evaluate.add_argument("--baseline", help="JSON report to compare against (regression gate)")
    evaluate.add_argument("--output", help="write the report here")
    args = parser.parse_args(argv)

    from nexus_ai.core.config import get_settings
    settings = get_settings()

    if args.command == "serve":
        import uvicorn
        uvicorn.run("nexus_ai.main:app_factory", factory=True, host=args.host, port=args.port)
        return 0

    from nexus_ai.core.logging import setup_logging
    setup_logging()

    if args.command == "gateway":
        import uvicorn

        from nexus_ai.cache.backend import MemoryCache
        from nexus_ai.cache.layers import Cache
        from nexus_ai.container import build_cache_backend
        from nexus_ai.db.session import Database
        from nexus_ai.gateway.app import create_gateway_app
        from nexus_ai.gateway.providers import build_providers
        from nexus_ai.gateway.service import LLMGateway
        backend = build_cache_backend(settings) if settings.REDIS_URL else MemoryCache()
        db = Database(settings.DATABASE_URL)
        db.create_schema() if settings.AUTO_CREATE_SCHEMA else None
        service = LLMGateway(settings, build_providers(settings),
                             Cache(backend, settings.CACHE_TTL_SECONDS), backend, db)
        uvicorn.run(create_gateway_app(service, settings.GATEWAY_API_KEY), host=args.host,
                    port=args.port)
        return 0

    from nexus_ai.container import build_container
    container = build_container(settings)
    try:
        if args.command == "init-db":
            container.db.create_schema()
            print("schema created")
        elif args.command == "worker":
            container.worker.run_forever()
        elif args.command == "seed":
            from nexus_ai.seed import seed
            info = seed(container)
            print(f"Seeded. Demo password for every user: {info['password']}")
            print("Users:", ", ".join(info["acme_users"]))
        elif args.command == "eval":
            return _evaluate(container, args)
    finally:
        container.close()
    return 0


def _evaluate(container, args) -> int:
    from sqlalchemy import select

    from nexus_ai.db.models import User
    from nexus_ai.evaluation.runner import (
        check_regression,
        evaluate_answers,
        evaluate_retrieval,
        load_cases,
    )
    from nexus_ai.security.principal import Principal

    with container.db.session() as session:
        user = session.scalar(select(User).where(User.email == "admin@acme.example"))
        if user is None:
            print("Run `nexus seed` first", file=sys.stderr)
            return 2
        principal = Principal(user.id, user.org_id, user.email, user.full_name, user.role,
                              user.department, user.clearance)
    cases = load_cases(args.dataset)
    report = {
        "retrieval": evaluate_retrieval(container.db, container.retrieval, principal, cases),
        "answers": evaluate_answers(container.agent, principal, cases),
        "embedder": container.embedder.model_name,
        "llm": "providers" if container.gateway.available else "extractive (no LLM configured)",
    }
    print(json.dumps(report, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))["answers"]
        if problems := check_regression(report["answers"], baseline):
            print("REGRESSION:", *problems, sep="\n  ", file=sys.stderr)
            return 1
    return 0
