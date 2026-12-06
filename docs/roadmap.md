# Roadmap / backlog

Honest list of what separates this from a hardened production system.

**Verify what exists (highest value)**
- Build and run the Docker images and compose stack in CI; add a smoke test (`/health/ready`, upload, query).
- Run against Qdrant server and MinIO in CI services; add live-provider contract tests behind a secret.
- Enable `EMBEDDING_PROVIDER=sentence-transformers` + cross-encoder in an `ml` CI job and re-baseline the golden set; add an LLM-judge evaluation.

**Security**
- SSO (OIDC/SAML) + SCIM, MFA, per-tenant encryption keys, external audit-hash anchoring.
- Dependency and container scanning, SBOM, independent penetration test.

**Scale & reliability**
- Move BM25 to a shared index (OpenSearch or Qdrant sparse vectors); worker autoscaling; pooled MCP connections.
- Load tests with a realistic corpus (10^5–10^6 chunks); SLOs and alerting rules on the existing metrics.

**Product**
- Streaming answers (SSE), conversation memory, feedback capture feeding the eval set, document-level analytics, additional connectors (SharePoint, Drive, Confluence), multilingual embeddings, LLM-driven planner behind a flag.
