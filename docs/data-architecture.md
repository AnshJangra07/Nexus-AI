# Data architecture

## PostgreSQL (SQLite in dev/tests) — source of truth

| Table | Purpose / notable columns |
|---|---|
| `organizations` | tenant; `corpus_epoch`, `acl_epoch` (bumped to invalidate caches) |
| `users` | `role`, `department`, `clearance`, `token_version` (bump = revoke all tokens), argon2 hash |
| `documents` | logical document: title, department, type, `classification`, `allowed_principals` |
| `document_versions` | one per upload: `status` (pending/active/archived/failed), sha256, storage key |
| `chunks` | text, position, token count, version FK |
| `chunk_entities` | reference codes found in chunks (graph edges) |
| `embedding_cache` | content-hash → vector reuse across versions |
| `ingestion_jobs` | durable queue: state, attempts, `run_after`, lock owner/time, error |
| `query_runs` | question, answer, citations, trace, latency, cache hit |
| `llm_calls` | provider, model, tokens, cost, latency, outcome |
| `approval_requests` | tool write actions awaiting a second person |
| `audit_events` | append-only, hash-chained (`prev_hash`, `hash`) |

Every table with tenant data carries `org_id`; every query filters on it. Schema changes go through Alembic (`migrations/`); CI checks the migration equals the models.

## Qdrant — derived index

One collection (cosine). Point id = chunk id. Payload: `org_id, document_id, version_id, status, allow[] (principals), department, document_type, classification`. Keyword indexes on the filter fields (server mode). The index is rebuildable from Postgres + object storage; a dimension mismatch against the configured embedder is refused at startup rather than silently corrupting results. Version activation/archival updates payload `status` in place.

## Object store

Original uploads, keyed by org/document/version. Local filesystem by default, MinIO (S3 API) in compose.

## Redis — cache only (nothing durable)

Key = `nexus:<layer>:<sha256 of key parts>`; layers and their scope:

| Layer | Key parts | TTL |
|---|---|---|
| `embedding` | embedder model, text | 24 h |
| `retrieval` | org, user's authorised-version fingerprint, epochs, query, filters, strategy | default |
| `answer` | fingerprint of visible versions, epochs, embedder, normalised question | default |
| `semantic` | same scope as `answer`; list of (question, vector, answer) | default |
| `llm` | provider/model, prompt digest | default |
| rate limits | tenant + minute window | 60 s |

Invalidation is by **epoch**, not by deleting keys: any document or ACL change bumps the org epoch, making older keys unreachable; TTL reclaims them. Personal questions ("my leave balance") are never cached. If Redis is unreachable the cache wrapper degrades to a miss and the request proceeds.
