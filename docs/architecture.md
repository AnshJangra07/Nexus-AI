# Architecture

## System context

```mermaid
flowchart LR
  UI[React UI] --> API
  subgraph API[FastAPI service]
    AUTH[Auth / RBAC / rate limit] --> ROUTES[Routes]
    ROUTES --> AGENT[LangGraph agent]
    ROUTES --> DOCS[Document service]
  end
  DOCS --> OBJ[(Object store: local / MinIO)]
  DOCS --> JOBS[(Postgres: job queue)]
  JOBS --> WORKER[Ingestion workers xN]
  WORKER --> QD[(Qdrant)]
  WORKER --> PG[(Postgres: metadata, chunks, audit)]
  AGENT --> RET[Retrieval service]
  RET --> QD
  RET --> PG
  AGENT --> GW[LLM gateway]
  GW --> PROV[Groq / HF / Ollama]
  AGENT --> TOOLS[Tool service]
  TOOLS --> MCP[MCP servers over stdio]
  AGENT -.-> CACHE[(Redis or memory)]
  RET -.-> CACHE
  GW -.-> CACHE
  API --> OBS[/metrics + OTel/]
```

The API and workers are the same image with different commands (`nexus serve`, `nexus worker`). The gateway can run in-process or as its own service (`nexus gateway`) so provider keys live in one place.

## Agent workflow

```mermaid
flowchart TD
  G[guard] -->|blocked| AB[abstain]
  G --> P[plan]
  P --> R[retrieve]
  R --> GR[grade]
  GR -->|insufficient and attempts left| RW[rewrite] --> R
  GR -->|insufficient, no budget| AB
  GR -->|needs a tool| T[tools] --> S
  GR -->|sufficient| S[synthesise]
  S --> V[verify]
  V -->|grounded| OUT([answer + citations])
  V -->|repair failed| AB
```

Budgets bound every path: retrieval attempts, LLM calls, a wall-clock deadline and LangGraph `recursion_limit`. Planning and grading are deterministic heuristics so behaviour is reproducible and testable without a model; the LLM only writes the final answer and produces structured output. Without an LLM the synthesise node produces an extractive answer, so the platform degrades instead of failing.

## Retrieval pipeline

1. Resolve the caller's **authorised version set** (org, status, ACL principals, clearance).
2. Dense search in Qdrant with that set as a payload filter; BM25 over only those versions.
3. Reciprocal Rank Fusion, then rerank (lexical by default, cross-encoder optional).
4. Entity-graph expansion: reference codes found in top chunks pull in the chunks that define them (bounded hops).
5. Hydrate from the database (authoritative re-check of access), compress to the most relevant sentences.

## Ingestion pipeline

`upload → sha256 duplicate check → object store → version row (pending) → job` then in a worker: `extract → (OCR) → chunk → injection screen → embed (reuse by content hash) → upsert vectors → activate version`. Each step is idempotent so a crash and retry converges; a new upload of the same document archives the previous version when the new one activates, and bumps the tenant `corpus_epoch` so caches miss.

## Trust boundaries

Browser ⇄ API (JWT) · API ⇄ database/Qdrant/Redis (private network) · API ⇄ gateway (shared key) · gateway ⇄ providers (TLS, third party) · API ⇄ MCP server (process boundary, args validated, output treated as untrusted). See [threat-model.md](threat-model.md).
