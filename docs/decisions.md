# Design decisions (ADR summary)

Each entry: decision, why, and the trade-off you should be ready to defend.

1. **Authorize before ranking, not after.** Filtering results after retrieval leaks via scores, counts and cache. We restrict the candidate set (vector filter, BM25 over allowed versions) and re-check in the DB. *Cost:* per-request authorised-set computation; mitigated by caching keyed on the visible-set fingerprint.
2. **404 instead of 403 for forbidden documents.** Prevents existence probing. *Cost:* slightly harder debugging.
3. **Postgres-backed job queue instead of Celery/Kafka.** One less moving part, transactional with the data (`SKIP LOCKED`). *Cost:* lower throughput ceiling than a broker; the `JobQueue` interface allows swapping.
4. **Epoch-based cache invalidation.** Bumping a counter is O(1) and race-free versus scanning/deleting keys. *Cost:* stale keys linger until TTL.
5. **Deterministic planner/grader, LLM only for synthesis.** Reproducible, testable, cheap, bounded. *Cost:* less flexible than an LLM planner; the node boundaries are where an LLM router can be added.
6. **Extractive fallback instead of failing without an LLM.** Availability and offline demos. *Cost:* answers are less fluent; faithfulness metric is trivially 1.0 in this mode, so we say so.
7. **Hash embedder as the default.** Zero downloads, deterministic CI. *Cost:* lexical only — real semantic retrieval requires the `ml` extra. Stated openly in the README.
8. **Own BM25 + RRF rather than a library.** Needed to restrict the corpus per user and to keep non-negative IDF. *Cost:* we own the bugs; covered by unit tests.
9. **Separate LLM gateway.** Central keys, budgets, breaker and cost accounting; runnable as a service or in-process. *Cost:* one more hop (a `RemoteGateway` client with the same interface).
10. **MCP for tools.** Standard protocol, process isolation. *Cost:* subprocess start per call (simple and crash-isolated; pool it if latency matters).
11. **Hash-chained audit log.** Tamper-evidence without external infrastructure. *Cost:* serialised appends per tenant; anchor chain heads externally for stronger guarantees.
12. **SQLite for dev/tests, Postgres for production with integration tests on the real thing.** Fast feedback, with the concurrency-sensitive paths verified on Postgres.

## Likely interview questions

- *How do you prevent a cached answer from leaking?* → #1, #4 plus the visible-set fingerprint.
- *How do you know quality didn't regress?* → golden set, per-strategy metrics, CI gate against `benchmarks/baseline.json`; be upfront about the metric limits.
- *What breaks first at scale?* → single Postgres queue and per-request authorised-set computation; BM25 index is in-process per worker (move to OpenSearch/Qdrant sparse vectors).
- *What is not production-ready?* → see the README status table.
