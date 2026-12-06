# Threat model

Scope: the NEXUS AI services as shipped. Not covered: the host, cloud account, and third-party LLM providers' own security.

| # | Threat | Mitigation in code | Residual risk |
|---|---|---|---|
| 1 | Cross-tenant data access | `org_id` on every row and every query; vector payload filter; DB re-check after retrieval; tests with a second org | Bug in a new query path — covered only by tests that exist |
| 2 | Reading a document you may not see | ACL principals + classification clearance applied **before** ranking; forbidden = 404; tests assert no leakage in answers, citations, search and cache | Misconfigured ACL by an admin |
| 3 | Cache leaking answers across permission levels | Cache key includes fingerprint of the caller's visible versions + epochs; personal questions uncached; semantic hits need numeric/negation/term guards | Two users with identical visibility intentionally share |
| 4 | Prompt injection in documents | Chunk screening at ingest (flagged, neutralised), evidence passed to the model as quoted data, output verified for grounding, extractive output neutralised, tool args validated | Novel phrasing evades pattern matching; defence in depth relies on tool gating |
| 5 | Prompt injection driving tools | Allow-list; identity args overwritten from the principal; writes require another user's approval; no self-approval; sanitised results | A malicious approver |
| 6 | Credential theft / replay | Argon2id, short-lived JWT, `token_version` revocation, per-IP login/register rate limiting, production refuses weak `JWT_SECRET` | No MFA/SSO yet |
| 7 | Privilege escalation | Permission checks on every route (`users:manage`, `documents:write`, ...); admins cannot demote or lock themselves; any role/status change bumps `token_version` and `acl_epoch` | — |
| 8 | Audit tampering | Hash-chained events; `/admin/audit/verify` recomputes the chain (tested, incl. on Postgres) | Attacker with full DB write who also recomputes the chain; ship hashes to external WORM storage |
| 9 | Sensitive data to LLM providers/logs | PII/secret redaction on outputs and logs; only authorised evidence enters prompts | Data still leaves to the chosen provider — use Ollama for strict residency |
| 10 | Resource exhaustion / cost runaway | Upload size limit, per-tenant LLM rate limit and daily token budget, agent budgets, circuit breaker, job retry caps | No network-level DDoS protection; put behind a WAF/reverse proxy |
| 11 | Malicious uploads | Extension allow-list, PDF/DOCX signature check, size cap, extraction in worker, no execution of content | Parser CVEs (PyMuPDF, python-docx): keep dependencies patched, run workers unprivileged |
| 12 | Secrets in config | Compose requires secrets via env (`:?`); non-root container user; `.env` git-ignored | Env vars visible to host admins; use a secret manager |

Not done: independent penetration test, formal threat-modelling workshop, dependency scanning in CI (see [roadmap](roadmap.md)).
