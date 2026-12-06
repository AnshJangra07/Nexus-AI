"""Prometheus metrics."""

from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter("nexus_http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LATENCY = Histogram("nexus_http_request_seconds", "HTTP latency", ["method", "route"])
QUERIES = Counter("nexus_queries_total", "Agent queries", ["status", "mode"])
QUERY_LATENCY = Histogram("nexus_query_seconds", "End-to-end query latency")
STAGE_LATENCY = Histogram("nexus_stage_seconds", "Latency per pipeline stage", ["stage"])
CACHE_EVENTS = Counter("nexus_cache_events_total", "Cache lookups", ["layer", "result"])
LLM_CALLS = Counter("nexus_llm_calls_total", "LLM provider calls", ["provider", "task", "status"])
LLM_TOKENS = Counter("nexus_llm_tokens_total", "LLM tokens", ["provider", "kind"])
LLM_COST = Counter("nexus_llm_cost_usd_total", "Estimated LLM cost", ["provider"])
INGESTION_JOBS = Counter("nexus_ingestion_jobs_total", "Ingestion job outcomes", ["status"])
INGESTION_QUEUE_WAIT = Histogram("nexus_ingestion_queue_wait_seconds", "Time spent queued")
SECURITY_EVENTS = Counter("nexus_security_events_total", "Guardrail activations", ["kind"])
DEGRADED = Counter("nexus_degraded_total", "Dependency fallbacks", ["dependency"])
