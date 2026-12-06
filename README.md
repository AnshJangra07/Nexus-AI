# NEXUS AI — Enterprise Agentic Knowledge Intelligence Platform

A multi-tenant knowledge platform: upload company documents, ask questions, and get **cited, permission-aware answers** produced by a bounded LangGraph agent over hybrid retrieval, with an LLM gateway, caching, guardrails, tool use over MCP, evaluation and observability.

> **Honesty first.** Everything below marked ✅ is covered by automated tests or was executed end to end in development. Items marked ⚠️ are implemented but could **not** be exercised against the real external system. See [What is and isn't verified](#what-is-and-isnt-verified).

## Quick start (no Docker, no API keys)

```bash
uv sync                      # Python 3.11+
uv run nexus seed            # demo org "Acme", 6 users, 12 documents (indexed immediately)
uv run nexus serve           # http://127.0.0.1:8000  (API docs at /docs)

# optional web UI
cd apps/web && npm ci && npm run build && cd ../..   # served by the API from apps/web/dist
```

Demo logins (password `NexusDemo#2026`): `admin@`, `hr.manager@`, `fin.manager@`, `priya@`, `rohan@`, `auditor@` `acme.example`. A second org (Globex) exists to demonstrate tenant isolation. **Change or remove the seed in any real deployment.**

Without an LLM key the agent still answers: it composes an **extractive, cited answer** from the retrieved evidence. Set `GROQ_API_KEY` (or `HF_API_KEY` / `OLLAMA_BASE_URL`) to get LLM-synthesised answers through the gateway.

```bash
uv run pytest                 # 124 tests (4 of them need Postgres/Redis and are skipped unless `NEXUS_TEST_POSTGRES_URL` / `NEXUS_TEST_REDIS_URL` are set)
uv run nexus eval             # golden-set evaluation
uv run python benchmarks/bench.py
```

Full stack: `cp .env.example .env`, fill the required secrets, then `docker compose up --build` (add `--profile monitoring` for Prometheus + Grafana). Run `docker compose exec api nexus seed` for demo data.

## What it does

| Layer | Implementation |
|---|---|
| Identity & access | Argon2 passwords, JWT with server-side revocation (`token_version`), roles + departments + clearance levels, per-document ACL (`org`, `dept:x`, `role:x`, `user:id`), tenant isolation on every query. Forbidden documents return **404**, not 403, so existence never leaks. |
| Ingestion | Durable DB-backed job queue (`SKIP LOCKED`, retries with backoff, dead-letter, stale-lock reclaim), idempotent pipeline, sha256 duplicate detection, **document versioning** (active/archived, activate/rollback), incremental embedding reuse, OCR via Tesseract, extractors for PDF/DOCX/MD/TXT/CSV/HTML, prompt-injection screening of chunks. |
| Retrieval | Dense (Qdrant) + BM25 → Reciprocal Rank Fusion → rerank, entity-graph expansion for reference codes (e.g. `FIN-MA-021`) with multi-hop following, extractive context compression. **Authorization is applied before ranking** (vector filter + BM25 restricted to authorised versions), then re-checked against the DB. |
| Agent | LangGraph: guard → plan → retrieve → grade → (bounded rewrite loop) → tools → synthesise → verify → abstain. Hard budgets on attempts, LLM calls, wall-clock and recursion. Verifier checks grounding and citation validity, repairs or abstains. |
| LLM gateway | Provider adapters (Groq/HF OpenAI-compatible, Ollama), task→model-tier routing, retries honouring `Retry-After`, circuit breaker, fallback chain, structured-output validation, per-tenant rate limit and daily token budget, per-call cost/latency logging. Runs in-process or as a standalone service. |
| Caching | Exact + semantic caches, Redis or in-memory, **degrades to uncached** if Redis dies. Keys include corpus and ACL epochs and a fingerprint of the user's *visible documents*, so a cached answer can never cross a permission boundary. Semantic hits must also pass number/negation/term-overlap guards. |
| Tools (MCP) | Real MCP server over stdio (HR demo). Allow-list, Pydantic argument validation, identity forced from the authenticated principal (the model cannot ask for someone else's data), write actions need **a second person's approval** (atomic compare-and-set, no self-approval), results sanitised as untrusted text. |
| Guardrails & audit | Injection patterns, line-preserving neutralisation, PII/secret redaction (Luhn-checked cards), hash-chained tamper-evident audit log with `/admin/audit/verify`. |
| Evaluation | Recall/precision/MRR/nDCG per retrieval strategy, faithfulness, relevancy, citation correctness, hallucination rate, abstention and permission-leak cases, regression gate used in CI. |
| Observability | Prometheus metrics, OpenTelemetry spans, JSON logs with request ids, Grafana dashboard JSON. |
| Frontend | React + TypeScript (Vite): login, chat with citations and trace, documents, search, approvals, admin. |

## Architecture

```
React UI ─► FastAPI (auth, RBAC, rate limit, request-id)
              ├─► Ingestion: upload → object store → job queue ─► worker: extract→chunk→embed→index
              ├─► Agent (LangGraph) ─► Retrieval (Qdrant + BM25 + RRF + rerank + graph)
              │                    ├─► LLM Gateway (providers, routing, breaker, budgets)
              │                    └─► Tool service ─► MCP servers
              ├─► Cache (Redis | memory)      ├─► Postgres/SQLite (metadata, audit, queue)
              └─► /metrics, OTel traces
```

Details: [docs/architecture.md](docs/architecture.md) · [docs/data-architecture.md](docs/data-architecture.md) · [docs/threat-model.md](docs/threat-model.md) · [docs/decisions.md](docs/decisions.md) · [docs/roadmap.md](docs/roadmap.md)

## API summary (`/api/v1`, interactive docs at `/docs`)

`POST /auth/register|login`, `GET /auth/me` · `GET|POST|PATCH /users` · `POST|GET /documents`, `GET /documents/{id}`, `POST /documents/{id}/versions/{vid}/activate`, `PUT /documents/{id}/access`, `DELETE /documents/{id}` · `POST /search` · `POST /query`, `GET /queries[/{id}]` · `GET /tools`, `GET /approvals`, `POST /approvals/{id}/decide` · `GET /admin/jobs`, `POST /admin/jobs/{id}/retry`, `GET /admin/audit`, `GET /admin/audit/verify`, `GET /admin/usage` · `GET /health/live|ready`, `GET /metrics`.

## Measured numbers

From `benchmarks/bench.py` (150 synthetic docs, SQLite + in-memory Qdrant + hash embedder, single sandbox VM — **not** a production capacity figure):

| Metric | Value |
|---|---|
| Ingestion | ~37 documents/s |
| Hybrid search latency | p50 19 ms, p95 28 ms |
| Agent answer, cold (extractive) | ~99 ms |
| Agent answer, exact-cache hit | ~3.6 ms |

Golden set (`data/golden/acme.json`, 14 answer cases, 11 retrieval cases): recall@5 = 1.0, MRR 0.87, nDCG 0.95, answer pass rate 1.0, hallucination 0.0, 0 permission leaks. Caveats: the corpus is tiny so precision@5 is low by construction; faithfulness is 1.0 **by construction** in extractive mode (the answer is made of retrieved sentences) and becomes a real measurement only with an LLM configured; metrics are lexical proxies, not an LLM judge.

## What is and isn't verified

| Area | Status |
|---|---|
| API, auth, RBAC, ACL, tenant isolation, versioning, ingestion, agent, gateway logic, cache, guardrails, audit chain, evaluation | ✅ automated tests (124 total) |
| PostgreSQL queue concurrency, audit chain on Postgres, Redis degradation | ✅ integration tests against real Postgres 16 / Redis |
| Alembic migration matches the models | ✅ `alembic check` |
| Real MCP server over stdio | ✅ tested with the official SDK |
| Web UI | ✅ built and exercised in a real browser |
| `docker compose config` | ✅ validates (all required variables) |
| CI (ruff, tests with real Postgres + Redis services, migrations, golden-set gate, web build, image build) | ✅ green on `main` |
| Docker image builds | ✅ built by the CI `docker` job on GitHub Actions |
| Compose stack runs end to end (migrate → api/worker/gateway, MinIO, Qdrant server) | ⚠️ not run: no Docker daemon in the dev sandbox |
| Qdrant **server** mode, MinIO storage backend | ⚠️ only embedded Qdrant and local storage were run |
| Real LLM providers (Groq, HF, Ollama) | ⚠️ tested with mocked HTTP transports only; no live key was available |
| Semantic embeddings / cross-encoder reranker | ⚠️ model downloads were blocked; the default `hash` embedder is **lexical only** (no synonyms/paraphrase). Install `uv sync --extra ml` and set `EMBEDDING_PROVIDER=sentence-transformers` for real semantic search |
| OpenTelemetry export, Grafana dashboard against live Prometheus | ⚠️ not exercised |
| Load/scale testing, third-party penetration test | ❌ not done |

## Known limitations

- Planner/router are deterministic heuristics, not LLM-driven; the LLM is used for synthesis and structured output only.
- The HR tool server is a demo stand-in for a real HR API; its data is a local JSON file.
- Semantic cache and retrieval quality with the hash embedder are lexical.
- Single-region, no SSO/SAML/SCIM, no per-tenant encryption keys (see [roadmap](docs/roadmap.md)).
- `ALLOW_ORG_REGISTRATION` defaults to true for demos; disable it for a closed deployment.

## Repository layout

```
src/nexus_ai/   core · db · security · cache · observability · ingestion · retrieval · gateway
                tools · agents · evaluation · api · cli.py · seed.py
tests/          unit, API, ingestion, gateway, agent, tools, evaluation, integration
apps/web/       React + TypeScript UI          migrations/   Alembic
benchmarks/     bench.py, baseline.json (CI regression gate)
infrastructure/ Prometheus + Grafana           data/         sample docs, golden set
```

License: add one before publishing wider (none chosen yet).
